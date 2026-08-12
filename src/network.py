import numpy as np 
from src.activations import softmax,reLU
from src.loss import one_hot_encoding 
from src.data_loader import load_data 
def initialize_parameters():
    np.random.seed(42)
    W1 = np.random.rand(10,784) - 0.5 
    B1 = np.random.rand(10,1) - 0.5
    
    W2 = np.random.rand(10,10) - 0.5
    B2 = np.random.rand(10,1) - 0.5
    
    return W1,B1,W2,B2 
    
def forward_propagation(W1,B1,W2,B2,X):
    Z1 = W1@X + B1 
    A1 = reLU(Z1)
    Z2 = W2@A1 + B2 
    A2 = softmax(Z2)
    
    return Z1,A1,Z2,A2

def backward_propagation(W1,B1,W2,B2,Z1,A1,Z2,A2,X,Y):
    X_train , Y_train , X_dev , Y_dev , m , n = load_data()
    m_train = X_train.shape[1]
    One_hot_Y = one_hot_encoding(Y)
    dZ2 = A2 - One_hot_Y
    dW2 = (1/m_train) * dZ2@A1.T
    dB2 = (1/m_train) * np.sum(dZ2,axis = 1,keepdims=True)
    dZ1 = W2.T@dZ2 * (Z1 > 0 ) 
    dW1 = (1/m_train) * dZ1@X.T
    dB1 = (1/m_train) * np.sum(dZ1,axis = 1,keepdims=True)
    return dW1,dB1,dW2,dB2

def update_parameters(W1,B1,W2,B2,dW1,dB1,dW2,dB2,learning_rate):
    W1 = W1 - learning_rate * dW1
    B1 = B1 - learning_rate * dB1
    W2 = W2 - learning_rate * dW2
    B2 = B2 - learning_rate * dB2
    
    return W1,B1,W2,B2

def predict(W1,B1,W2,B2,X):
    Z1,A1,Z2,A2 = forward_propagation(W1,B1,W2,B2,X)
    Y_pred = np.argmax(A2,axis=0)
    return Y_pred
