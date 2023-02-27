from http import client
import math
import random
import sys

import pandas as pd
import numpy as np

from collections import Counter, defaultdict
from copy import copy

from fast_histogram import histogram1d

from federated_gbdt.models.base.tree_base import TreeBase
from federated_gbdt.models.base.tree_node import DecisionNode
from federated_gbdt.models.base.jit_functions import _calculate_gain, _calculate_weight  # funcs

from federated_gbdt.models.gbdt.components.split_candidate_manager import SplitCandidateManager
from federated_gbdt.models.gbdt.components.privacy_accountant import PrivacyAccountant
from federated_gbdt.models.gbdt.components.train_monitor import TrainMonitor

from federated_gbdt.core.pure_ldp.frequency_oracles.hybrid_mechanism.hybrid_mech_client import HMClient
from federated_gbdt.core.loss_functions import LeastSquareLoss

from sklearn.preprocessing import LabelBinarizer



class PrivateGBDT(TreeBase):

    def __init__(self, n, num_trees=2, max_depth=4, # Default tree params
                 task_type="regression", loss=LeastSquareLoss(),
                 reg_lambda=1, reg_gamma=1e-7, reg_eta=1, reg_delta=2,  # Regularisation params
                 min_samples_split=2, min_child_weight=0,  # Regularisation params
                 sketch_type="uniform", sketch_eps=0.001, sketch_rounds=float("inf"), bin_type="all", range_multiplier=1, hist_bin=32, categorical_map=None,  # Sketch params
                 dp_method="", accounting_method="rdp_scaled_improved", epsilon=1, gradient_clipping=False,  # DP params
                 tree_budgets=None, level_budgets=None, gradient_budgets=None, # DP params
                 grad_clip_const=None, # DP params
                 split_method="hist_based", weight_update_method="xgboost", training_method="boosting",# training method params
                 track_budget=True, split_method_per_level=None, sigma=None, verbose=False, output_train_monitor=False):

        super(PrivateGBDT, self).__init__(min_samples_split=min_samples_split, max_depth=max_depth, task_type=task_type)
        self.output_train_monitor = output_train_monitor

        # Training type
        self.training_method = training_method
        self.loss = loss

        self.weight_update_method = weight_update_method # xgboost vs gbm updates
        self.split_method = split_method # Determines how splits are chosen - hist_based, partially_random, totally_random, hybrid_random
        self.split_method_per_level = split_method_per_level



        if self.split_method in ["hist_based", "partially_random", "totally_random", "node_based"]:
            self.split_method_per_level = [self.split_method]*self.max_depth

        if self.split_method == "hybrid_random" and self.split_method_per_level is None:
                self.split_method_per_level = ["totally_random"] * self.max_depth # By default just do totally random


        # Base Parameters
        self.n = n
        self.num_trees = num_trees
        self.feature_list = None
        self.num_features = None
        self.client_X_train = None
        self.client_feature_bin = [[] for i in range(n)] #为每个client建立装桶表
        self.client_gradient_histogram, self.client_hessian_histogram = [[] for i in range(n)], [[] for i in range(n)]

        # Tracking vars
        self.train_monitor = TrainMonitor(0)

        # Regularisation Parameters
        self.reg_lambda = reg_lambda  # L2 regularisation on weights
        self.reg_gamma = reg_gamma  # Equivalent to the min impurity score needed to split a node further (or just leave it as a leaf)
        self.reg_delta = reg_delta

        self.min_child_weight = min_child_weight  # Minimum sum of instance weight (hessian) needed in a child, if the sum of hessians less than this then the node is not split further
        self.min_samples_split = min_samples_split

        self.reg_eta = reg_eta  # Learning rate - multiplicative factor on weights



        # Binning / Sketching Parameters for Feature Splits
        self.split_candidate_manager = SplitCandidateManager(hist_bin, self.num_trees,
                                                             sketch_type, sketch_rounds, categorical_map,
                                                             sketch_eps, bin_type, range_multiplier)

        # Privacy (DP) Parameters
        self.dp_method = dp_method
        self.track_budget = track_budget
        self.verbose = verbose
        # The delta value of 1e-5 is a placeholder that is updated to 1/n when the dataset is being trained
        self.privacy_accountant = PrivacyAccountant(accounting_method, epsilon, 1e-5, dp_method,
                                                    self.num_trees, self.max_depth, self.split_method, self.training_method, self.weight_update_method,
                                                    split_method_per_level=self.split_method_per_level,
                                                    tree_budgets=tree_budgets, gradient_budgets=gradient_budgets, level_budgets=level_budgets,
                                                    sketch_type=self.split_candidate_manager.sketch_type, sketch_rounds=self.split_candidate_manager.sketch_rounds,
                                                    task_type=self.task_type, sigma=sigma, grad_clip_const=grad_clip_const, gradient_clipping=gradient_clipping,
                                                    verbose=self.verbose)



    # Gradient/Hessian Calculations
    # ---------------------------------------------------------------------------------------------------

    def _compute_grad_hessian_with_samples(self, y, y_pred):
        """
        Called at the start of every tree, computes gradients and hessians for every observation from the previous predictions of the ensemble

        If using a LDP method, the perturbation is done here and the tree is formed as a post-processing step on the LDP perturbed gradients

        Otherwise, the raw gradients are passed to the model from fit() to  _build_tree() and they are perturbed later on in _add_dp_noise()

        :param y: True labels
        :param y_pred: Predicted labels
        :return: List of gradients and hessians
        """
        grads = self.loss.compute_grad(y, y_pred)
        hess = self.loss.compute_hess(y, y_pred)
        #print(grads[:10])
        return grads, hess

    def _local_gradient_calculation(self, n, client_y_train, client_y_pred):
        """
        :param n: number of clients
        :param client_y_train: True labels on each client, n x num_samples in total 
        :param client_y_pred: Predicted labels
        :return: List of gradients and hessians
        """
        grads, hess = [[] for i in range(n)], [[] for i in range(n)]

        for cur_client in range(n):
            grads[cur_client] = self.loss.compute_grad(client_y_train[cur_client], client_y_pred[cur_client])
            hess[cur_client] = self.loss.compute_hess(client_y_train[cur_client], client_y_pred[cur_client])
        return grads, hess

    def _calculate_weight(self, total_grads, total_hess):
        """
        Calculates weight for leaf nodes

        :param total_grads: Total sum of gradients
        :param total_hess:  Total sum of hessians
        :return: Weight for leaf node
        """
        # if total_hess < self.min_hess:
        #     total_hess = 0
        return _calculate_weight(total_grads, total_hess, self.reg_delta, self.reg_lambda)


    def _calculate_gain(self, total_grads, total_hess):
        """
        Calculates gain from sum of gradients and sum of hessians

        :param total_grads: Sum of gradients
        :param total_hess: Sum of hessians
        :return: Gain score
        """
        return _calculate_gain(total_grads, total_hess, self.reg_lambda)
       

    def _calculate_split_score(self, left_gain, right_gain, total_gain):
        return 0.5 * (left_gain + right_gain - total_gain) - self.reg_gamma

    def _calculate_leaf_weight(self, total_grads, total_hess):
        """
        Calculates weight for leaf nodes, with optional learning rate specified by self.reg_eta

        :param total_grads: Sum of gradients
        :param total_hess: Sum of hessians
        :return: Leaf weight
        """
        return self._calculate_weight(total_grads, total_hess) * self.reg_eta  # Multiply the weight by the learning rate for leaf values

    def _gradient_based_data_filtering(self, grads, X):
        #print(grads)
        run_index = []
        for ind in range(X.shape[0]):
            if grads[ind] < 1 and grads[ind] > -1:
                run_index.append(ind)
        run_index = np.array(run_index)
        #print(run_index.size)
        return run_index

    def _local_gradient_filtering(self, n, client_grads):
        #print(grads)
        client_filtered_index = [[] for i in range(n)]
        for cur_client in range(n):
            for ind in range(client_grads[cur_client].shape[0]):
                if client_grads[cur_client][ind] < 1 and client_grads[cur_client][ind] > -1:
                    client_filtered_index[cur_client].append(ind)
            client_filtered_index[cur_client] = np.array(client_filtered_index[cur_client])
        #print(run_index.size)
        return client_filtered_index

    # Main training logic
    # ---------------------------------------------------------------------------------------------------

    # Public method to train the model
    def fit(self, n, client_X_train, client_y_train, X):
        """
        Main training loop

        :param X: Training data as a pandas dataframe/ numpy array
        :param y: Training labels
        :return: self (trained GBDT model)
        """
        X = self._convert_df(X)
        for i in range(n):
            client_X_train[i] = self._convert_df(client_X_train[i])
        self.num_features = client_X_train[0].shape[1]
        self.feature_list = range(0, self.num_features)  
        # print(self.feature_list) range(0, 7)
        self.train_monitor.update_num_clients(n)

        # Calculate split candidates
        self.train_monitor.start_timing_event("server", "initial split candidates")
        self.split_candidate_manager.find_split_candidates(X, 0, None, features_considering=self.feature_list)  
        self.train_monitor.end_timing_event("server", "initial split candidates")

        # TODO: Track comm (split candidates)
        self.train_monitor.update_received(range(0, X.shape[0]), 8*len(self.split_candidate_manager.feature_split_candidates)*len(self.split_candidate_manager.feature_split_candidates[0]))

        self.privacy_accountant.update_feature_candidate_size(self.split_candidate_manager.feature_split_candidates)

        self.clien_X_train = client_X_train #.values?
        for i in range(n):
            client_y_train[i] = client_y_train[i].values.reshape(-1)
        


        self.train_monitor.start_timing_event("server", "initialise model weights")
        # ----
        self.train_monitor.client_y_pred = list(range(n))
        for cur_client in range(n):
            self.train_monitor.client_y_pred[cur_client] = np.zeros(client_y_train[cur_client].shape[0])
        # ----
        self.train_monitor.client_current_y_pred = list(range(n))
        for i in range(n):
            self.train_monitor.client_current_y_pred[i] = np.zeros(client_y_train[i].shape[0])
        # Initialise Gaussian DP parameters
        if "gaussian" in self.dp_method:
            self.privacy_accountant.assign_budget(self.privacy_accountant.epsilon, 1 / X.shape[0], num_clients=n, num_features=X.shape[1]) # Update delta to 1/n
        self.train_monitor.end_timing_event("server", "initialise model weights")



        # Form histogram bin assignments for each feature - this caching saves a lot of time for histogram based gradient aggregation later on
        self.train_monitor.start_timing_event("client", "histogram building")
        # 每个client的J个feature都有其装桶方式（即第几号样本装入第几号桶）
        for i in range(0, self.num_features):
            for client in range(n):
                self.client_feature_bin[client].append(np.digitize(self.clien_X_train[client][:, i], bins=[-np.inf] + list(np.array(self.split_candidate_manager.feature_split_candidates[i]) + 1e-11) + [np.inf]))
        # print(self.client_feature_bin[client][0].shape) # = 73
        self.train_monitor.end_timing_event("client", "histogram building")



        # self.feature_bin = np.array(self.feature_bin)
        features = np.array(range(0, self.num_features))

        for i in range(0, self.num_trees):
            print("training ",i+1,"-th tree")
            self.train_monitor.node_count = -1 # Reset node count for new trees


            self.train_monitor.start_timing_event("server", "pre-tree ops")
            split_constraints = {i : [0, len(self.split_candidate_manager.feature_split_candidates[i])+1] for i in range(0,self.num_features)}
            # print(split_constraints) {0: [0, 33], 1: [0, 33], 2: [0, 33], 3: [0, 33], 4: [0, 33], 5: [0, 33], 6: [0, 33]}
            if i != 0:
                self.privacy_accountant.update_tree() # Increment tree count in privacy_accountant, used to index tree_budgets
            self.train_monitor.end_timing_event("server", "pre-tree ops")


            self.train_monitor.start_timing_event("client", f"computing gradients")
            client_grads, client_hess = self._local_gradient_calculation(n, client_y_train, self.train_monitor.client_y_pred)
            self.train_monitor.end_timing_event("client", f"computing gradients")
            self.train_monitor.gradient_info = [client_grads, client_hess] # Append to gradient_info, at each node this is retrieved and privatised with DP to calculate feature scores etc

            
            client_filtered_index = self._local_gradient_filtering(n, client_grads)
            # print(client_filtered_index[0])
            tree = self._build_tree(X, n, features, client_filtered_index ,None, None,
                                    split_constraints=split_constraints)
            self.trees.append(tree) # Build and add tree to ensemble
            #self._traverse_tree(tree)

            self.train_monitor.start_timing_event("server", "post-tree ops")

            
            #self.train_monitor.y_weights += self.train_monitor.client_y_pred # Update weights

            self.train_monitor.leaf_gradient_tracker[0].append(self.train_monitor.gradient_total[0])
            self.train_monitor.leaf_gradient_tracker[1].append(self.train_monitor.gradient_total[1])

            self.train_monitor.end_timing_event("server", "post-tree ops")

            # Reset tracking vars
            self.train_monitor._update_comm_stats(self.split_method, self.training_method)
            self.train_monitor.reset()


        self.root = self.trees[0]


        if self.verbose:
            print("Number of trees trained", len(self.trees))
            if self.dp_method != "":
                # Track budget spent by participants - for debugging
                scale_factor = 2 if self.privacy_accountant.gradient_method == "vector_mechanism" else 1
                print("\n[Ledger] Average number of queries done by a participant :", np.mean(self.privacy_accountant.ledger)/scale_factor)
                print("[Ledger] Minimum queries done by a participant:", np.min(self.privacy_accountant.ledger)/scale_factor)
                print("[Ledger] Maximum queries done by a participant:", np.max(self.privacy_accountant.ledger)/scale_factor, "\n")

        #self.y_weights = self.train_monitor.y_weights
        # if self.output_train_monitor:
        #     print(f"Size of dataset n,m={self.X.shape}")
        #     self.train_monitor.output_summary()
        return self

    def _calculate_feature_split(self, features_considering, current_depth, total_gain, feature_split_constraints):
        """

        Calculates split scores for a specific features and all their split candidate values

        :param feature_i: Feature index
        :param feature_values: Feature values
        :param current_depth: Current depth in the tree
        :param total_gain: Total gain
        :param total_grads: Total grads
        :param total_hess: Total hess
        :param grads: list of grads
        :param hess: list of hess
        :return:
        """
        # Iterate through all unique values of feature column i and calculate the impurity
        values = []
        current_max_score = -1e20 #-np.inf
        split_method = self.split_method_per_level[current_depth]
        self.current_tree_depth = max(self.train_monitor.current_tree_depth, current_depth)

        valid_features = []
        for i in features_considering:
            if feature_split_constraints[i][0] < min(feature_split_constraints[i][1], len(self.split_candidate_manager.feature_split_candidates[i])): # Ignore features that cannot be split on any further
                valid_features.append(i)

        if len(valid_features) == 0:
            return []

        
        for feature_i in valid_features:
            split_constraints = feature_split_constraints[feature_i]

            if split_method == "hist_based":
                cumulative_grads = np.cumsum(self.private_gradient_histogram[feature_i][split_constraints[0]: split_constraints[1]+1])
                cumulative_hess = np.cumsum(self.private_hessian_histogram[feature_i][split_constraints[0]: split_constraints[1]+1])
                total_grads_cu = cumulative_grads[-1]
                total_hess_cu = cumulative_hess[-1]

            for j, threshold in enumerate(self.split_candidate_manager.feature_split_candidates[feature_i]):

                if split_constraints[0] <= j <= split_constraints[1]: # Only add split if it isn't one-sided (based on public knowledge of previous splits)
                    # Calculate impurity score of proposed split
                    if split_method == "hist_based":
                        left_grads_sum = cumulative_grads[j-(split_constraints[0])]
                        left_hess_sum = cumulative_hess[j-(split_constraints[0])]

                        right_grads_sum = total_grads_cu - left_grads_sum
                        right_hess_sum = total_hess_cu - left_hess_sum


                        split_score = self._calculate_split_score(self._calculate_gain(left_grads_sum, left_hess_sum), self._calculate_gain(right_grads_sum, right_hess_sum), total_gain)
                        
                    if split_score > current_max_score:
                        # Divide X and y depending on if the feature value of X at index feature_i meets the threshold
                        values = [feature_i, j, threshold, split_score, (left_grads_sum, left_hess_sum, right_grads_sum, right_hess_sum)]
                        current_max_score = split_score
        #print(split_score)
        return values

    def _form_private_gradient_histogram(self, grads, hess, features_considering, split_index, current_depth, adaptive_hessian=False):
        self.train_monitor.start_timing_event("server", "initialise private histogram")
        self.train_monitor.start_timing_event("client", "initialise private histogram")


        if current_depth == 0:
            self.gradient_histogram = {}
            self.hessian_histogram = {}
            self.private_gradient_histogram = {i: np.zeros(len(self.split_candidate_manager.feature_split_candidates[i])+1) for i in features_considering}
            self.private_hessian_histogram = {i: np.zeros(len(self.split_candidate_manager.feature_split_candidates[i])+1) for i in features_considering}

        self.client_gradient_histogram  = [ [] for i in range(self.n)]
        self.client_hessian_histogram = [ [] for i in range(self.n)]

        self.train_monitor.end_timing_event("server", "initialise private histogram")
        self.train_monitor.end_timing_event("client", "initialise private histogram")

        for i in features_considering:
            self.train_monitor.start_timing_event("client", "forming gradient + hess histogram")
            num_bins = len(self.split_candidate_manager.feature_split_candidates[i])+1

            for cur_client in range(self.n):
                digitized = self.client_feature_bin[cur_client][i][split_index[cur_client].astype('int64')]
                self.client_gradient_histogram[cur_client] = np.array(histogram1d(digitized, bins=num_bins, range=[0, num_bins+0.1], weights=grads[cur_client])) # Fast C histogram implementation
                self.client_hessian_histogram[cur_client] = np.array(histogram1d(digitized, bins=num_bins, range=[0, num_bins+0.1], weights=hess[cur_client]))

            self.train_monitor.end_timing_event("client", "forming gradient + hess histogram")
            self.train_monitor.start_timing_event("server", "adding noise to gradient + hess histogram")
            if self.dp_method != "":
                self.gradient_histogram[i] = sum(self.client_gradient_histogram)
                self.hessian_histogram[i] = sum(self.client_hessian_histogram)
                #print(self.gradient_histogram[0].shape,i)
                self.private_gradient_histogram[i], self.private_hessian_histogram[i] = self.privacy_accountant._add_distributed_dp_noise(self.n, self.client_gradient_histogram, self.client_hessian_histogram,
                                                                                                            depth=current_depth,
                                                                                                            feature=i, histogram_row=True, noise_size=num_bins)
            self.train_monitor.end_timing_event("server", "adding noise to gradient + hess histogram")
            # TODO: Communication
            # if current_depth == 0 and adaptive_hessian:
            #     self.train_monitor.update_sent(range(0, self.X.shape[0]), 8*num_bins, increment_round=False)

        # TODO: Communication
        if current_depth == 0 and adaptive_hessian:
            self.train_monitor.client_rounds_sent[-1] += 1

        if self.dp_method == "":
            self.private_gradient_histogram, self.private_hessian_histogram = self.gradient_histogram, self.hessian_histogram

    def _get_node_id(self, depth, node_num):
        return str(depth) + "_" + str(node_num)

    def _build_tree(self, X, n, features, split_index, node_total_grads, node_total_hess,
                    current_depth=0, split_constraints=None, previous_node_num=1):
        """
        Main method for building a tree of the ensemble

        :param split_index: Boolean index of current observations in the node
        :param node_total_grads: Total gradients of the node
        :param node_total_hess: Total hessians of the node
        :param current_depth: Current depth of the node
        :return:
        """

        self.train_monitor.start_timing_event("server", "sampling features for node")
        features_considering = features
        self.train_monitor.node_count += 1
        self.privacy_accountant.current_node = self.train_monitor.node_count
        self.privacy_accountant.current_tree = len(self.trees)
        split_method = self.split_method_per_level[min(current_depth, self.max_depth-1)]
        self.train_monitor.end_timing_event("server", "sampling features for node")

        # 要换成按range来query，应该从这一步着手
        self.train_monitor.start_timing_event("client", "retrieving grads/hess for node")
        # Obtain raw gradients/hessians for the observations in the current node
        client_grads, client_hess = [[] for i in range(n)], [[] for i in range(n)]
        for cur_client in range(n):
            client_grads[cur_client] = self.train_monitor.gradient_info[0][cur_client][split_index[cur_client].astype('int64')]
            client_hess[cur_client] = self.train_monitor.gradient_info[1][cur_client][split_index[cur_client].astype('int64')]
        self.train_monitor.end_timing_event("client", "retrieving grads/hess for node")

        if current_depth == 0: # Update private grads at root node
            self._form_private_gradient_histogram(client_grads, client_hess, features_considering, split_index, current_depth) # Form privatised grads,hess
            if self.dp_method != "" and self.track_budget:
                self.privacy_accountant.commit_budget_to_ledger(split_index)
            node_total_grads = sum([i.sum() for i in self.private_gradient_histogram.values()])/len(self.private_gradient_histogram.values())
            node_total_hess = sum([i.sum() for i in self.private_hessian_histogram.values()])/len(self.private_hessian_histogram.values())

            self.train_monitor.root_gradient_tracker[0].append(node_total_grads)
            self.train_monitor.root_gradient_tracker[1].append(node_total_hess)

        # If the spliting conditions are satisfied then split the current node otherwise stop and make it a leaf
        if (node_total_hess >= self.min_child_weight) and (current_depth < self.max_depth):
            if split_method == "hist_based" and current_depth > 0:
                self._form_private_gradient_histogram(client_grads, client_hess, features_considering, split_index, current_depth) # Form privatised grads,hess

            self.train_monitor.start_timing_event("server", "calculating internal split")

            # Calculate current nodes total gain
            node_gain = self._calculate_gain(node_total_grads, node_total_hess)

            # Find best (feature, split) candidates for each feature
            split_data = self._calculate_feature_split(features_considering, current_depth, node_gain, split_constraints)

            # Commit budget spent by participants for computing split scores
            if self.dp_method != "" and self.track_budget:
                self.privacy_accountant.commit_budget_to_ledger(split_index)

            self.train_monitor.end_timing_event("server", "calculating internal split")

            left_split_index = [[] for i in range(n)]
            right_split_index = [[] for i in range(n)]
            if split_data:
                chosen_feature, bucket_index, chosen_threshold, largest_score, split_gradient_info = split_data

                for cur_client in range(n):
                    left_split_index[cur_client] = (self.clien_X_train[cur_client][split_index[cur_client].astype('int64'), chosen_feature] <= chosen_threshold)
                    # print(left_split_index[cur_client])
                left_grads_sum, left_hess_sum, right_grads_sum, right_hess_sum = split_gradient_info # Gradient information to pass to child nodes
                for cur_client in range(n):
                    right_split_index[cur_client] = split_index[cur_client][~left_split_index[cur_client]]
                    left_split_index[cur_client] = split_index[cur_client][left_split_index[cur_client]]
                    #print(left_split_index[cur_client],right_split_index[cur_client])
                
                #print(largest_score)
                if largest_score > self.reg_gamma:
                    self.train_monitor.start_timing_event("server", "updating split constraints")
                    # Update feature split constraints with valid feature split candidate index bounds - this stops the algo from picking one-sided splits later on
                    left_split_constraints = copy(split_constraints)
                    left_split_constraints[chosen_feature] = [left_split_constraints[chosen_feature][0], bucket_index-1]
                    right_split_constraints = copy(split_constraints)
                    right_split_constraints[chosen_feature] = [bucket_index+1, right_split_constraints[chosen_feature][1]]
                    #print(left_split_constraints[chosen_feature],right_split_constraints[chosen_feature]) #[0, 4] [6, 33]
                    self.train_monitor.end_timing_event("server", "updating split constraints")

                    # Build subtrees recursively for the right and left branches
                    self.train_monitor.last_feature = chosen_feature

                    left_num = 2*(previous_node_num)-1
                    right_num = 2*(previous_node_num)

                    left_branch = self._build_tree(X, n, features, left_split_index, left_grads_sum, left_hess_sum,
                                                   current_depth + 1, split_constraints=left_split_constraints, previous_node_num=left_num)
                    right_branch = self._build_tree(X, n, features, right_split_index, right_grads_sum, right_hess_sum,
                                                    current_depth + 1, split_constraints=right_split_constraints, previous_node_num=right_num)

                    self.train_monitor.internal_node_count[current_depth] += 1
                    return DecisionNode(node_id=str(current_depth) + "_" + str(previous_node_num), feature_i=chosen_feature, threshold=chosen_threshold, true_branch=left_branch, false_branch=right_branch, split_gain=largest_score, gradient_sum=node_total_grads, hessian_sum=node_total_hess, num_observations=len(split_index), depth=current_depth)

        self.train_monitor.start_timing_event("server", "leaf weight")
        # Calculate leaf weight based on DP grads/hess
        leaf_weight = self._calculate_model_update(X, node_total_grads, node_total_hess, None, None) # pass grads/hess
        self.train_monitor.end_timing_event("server", "leaf weight")

        # Update training information...
        self.train_monitor.gradient_total[0] += node_total_grads
        self.train_monitor.gradient_total[1] += node_total_hess
        self.train_monitor.leaf_count += 1
        for cur_client in range(n):
            self.train_monitor.client_y_pred[cur_client][split_index[cur_client].astype('int64')] += leaf_weight

        return DecisionNode(node_id=str(current_depth) + "_" + str(previous_node_num), value=leaf_weight, num_observations=len(split_index), gradient_sum=node_total_grads,
                            hessian_sum=node_total_hess,
                            split_gain=0,
                            feature_i=self.train_monitor.last_feature)

    def _calculate_model_update(self, X, node_total_grads, node_total_hess,  grads=None, hess=None):

            if node_total_hess <= self.privacy_accountant.min_hess:
                leaf_weight = 0
            else:
                node_total_grads = np.clip(node_total_grads, self.privacy_accountant.min_gradient*X.shape[0], self.privacy_accountant.max_gradient*X.shape[0])
                node_total_hess = np.clip(node_total_hess, self.privacy_accountant.min_hess*X.shape[0], self.privacy_accountant.max_hess*X.shape[0])
                leaf_weight = self._calculate_leaf_weight(node_total_grads, node_total_hess)
            #print(leaf_weight)
            return leaf_weight

