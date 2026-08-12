import numpy  as np 

def reLU(X):
    return np.maximum(0,X)

def softmax(Z2):
    ExpZ = np.exp(Z2)
    return ExpZ/np.sum(ExpZ,axis=0,keepdims=True)
