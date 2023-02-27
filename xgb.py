# Necessary imports
import numpy as np
import pandas as pd
import xgboost as xg
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error as MSE
import matplotlib.pyplot as plt
from xgboost import plot_tree
import dataloader as dl

# Load the data
# dataset = pd.read_csv("./data/bos_housing.csv")
# X, y = dataset.iloc[:, :-1], dataset.iloc[:, -1]
X, y = dl.energy()

# Splitting
train_X, test_X, train_y, test_y = train_test_split(X, y,
					test_size = 0.2, random_state = 1223)

# Instantiation
xgb_r = xg.XGBRegressor(objective ='reg:linear',
				n_estimators = 50, seed = 123)

# Fitting the model
xgb_r.fit(train_X, train_y)

# Predict the model
pred = xgb_r.predict(test_X)

# RMSE Computation
rmse = np.sqrt(MSE(test_y, pred))

print("RMSE : % f" %(rmse))

# load model.
plot_tree(xgb_r)
plt.show()