import numba
import math



# @numba.jit(nopython=True)
# def _calculate_weight(total_grads, total_hess, reg_lambda):
#     """
#     Calculates weight for leaf nodes

#     :param total_grads: Total sum of gradients
#     :param total_hess:  Total sum of hessians
#     :return: Weight for leaf node
#     """

#     weight = -1 * ((total_grads) / (total_hess + reg_lambda))
#     return weight

@numba.jit(nopython=True)
def _calculate_weight(total_grads, total_hess, reg_delta, reg_lambda):
    """
    Calculates weight for leaf nodes

    :param total_grads: Total sum of gradients
    :param total_hess:  Total sum of hessians
    :return: Weight for leaf node
    """

    weight = -1 * ((total_grads) / (total_hess + reg_lambda))

    if reg_delta != 0 and abs(weight) > reg_delta:
        return math.copysign(reg_delta, weight)  # Delta clipping
        
    else:
        return weight

@numba.jit(nopython=True)
def _calculate_gain(total_grads, total_hess, reg_lambda):
    """
    Calculates gain from sum of gradients and sum of hessians

    :param total_grads: Sum of gradients
    :param total_hess: Sum of hessians
    :return: Gain score
    """
    gain = (total_grads**2 / (total_hess + reg_lambda))
    return gain # G^2/H + lambda, with possible L1 regularisation and delta clipping on G
