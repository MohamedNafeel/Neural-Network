import numpy as np 
def one_hot_encoding(Y):
    one_hot = np.zeros((Y.size, 10))
    one_hot[np.arange(Y.size), Y] = 1
    return one_hot.T


def loss_function(Y,A2):
    One_hot_Y = one_hot_encoding(Y)
    loss_function = -np.sum(One_hot_Y * np.log(A2 + 1e-8)) / Y.size 
    return loss_function

