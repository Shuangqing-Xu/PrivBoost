import pandas as pd
import numpy as np

def Normalization2(x):
    return [(float(i)-np.mean(x))/(max(x)-min(x)) for i in x]

def scale(y):
    return (y-y.mean())/(y.max()-y.min())

def rescale(y, y_test, y_pred):
    mean = np.full((y_test.shape[0],), y.mean().values[0], dtype=float)
    mean2 = np.full((y_test.shape[0],1), y.mean().values[0], dtype=float)

    max = y.max().values[0]
    min = y.min().values[0]
    y_pred = y_pred*(max-min)+mean
    y_test = y_test*(max-min)+mean2
    return y_pred, y_test

def horizontally_split_data(n, X_train, X_test, y_train, y_test):
    client_X_train, client_X_test, client_y_train, client_y_test = [], [], [], []

    num = 0
    for i in range(0,n):
        start = num
        num = num + int(X_train.shape[0] / n)
        if i == n-1:
            num = X_train.shape[0]
        client_X_train.append(X_train.iloc[start:num,])
        client_y_train.append(y_train.iloc[start:num,])

    num = 0
    for i in range(0,n):
        start = num
        num = num + int(X_test.shape[0] / n)
        if i == n-1:
            num = X_test.shape[0]
        client_X_test.append(X_test.iloc[start:num,])
        client_y_test.append(y_test.iloc[start:num,])

    return client_X_train, client_X_test, client_y_train, client_y_test

def abalone():
    dataset = pd.read_csv("./data/abalone.data")
    X, y = dataset.iloc[:, :-1], dataset.iloc[:, -1:]
    X=X.drop(X.columns[0], axis=1)
    return X, y

def cal_housing():
    dataset = pd.read_csv("./data/cal_housing.csv")
    X, y = dataset.iloc[:, :-1], dataset.iloc[:, -1:]
    X=X.drop(X.columns[4], axis=1)
    return X, y

def energy():
    dataset = pd.read_csv("./data/energy.csv")
    X, y = dataset.iloc[:, :-1], dataset.iloc[:, -1:]
    return X, y

def bos_housing():
    dataset = pd.read_csv("./data/bos_housing.csv")
    X, y = dataset.iloc[:, :-1], dataset.iloc[:, -1:]
    return X, y

def wine():
    dataset = pd.read_csv("./data/wine.csv")
    X, y = dataset.iloc[:, :-1], dataset.iloc[:, -1:]
    return X, y
