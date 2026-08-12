import numpy as np 
from src.network import initialize_parameters , backward_propagation,forward_propagation,update_parameters
from src.loss import loss_function 

def gradient_descent(X,Y,learning_rate ,epochs):
    W1,B1,W2,B2 = initialize_parameters()
    loss_list = []
    accuracy_list = []
    
    
    for i in range(epochs):
        Z1,A1,Z2,A2 = forward_propagation(W1,B1,W2,B2,X)
        loss = loss_function(Y,A2)
        loss_list.append(loss)
        
        dW1,dB1,dW2,dB2 = backward_propagation(W1,B1,W2,B2,Z1,A1,Z2,A2,X,Y)
        W1,B1,W2,B2 = update_parameters(W1,B1,W2,B2,dW1,dB1,dW2,dB2,learning_rate)
        
        if i % 10 == 0:
            print(f"Loss after iteration {i}: {loss}")
            Y_pred = np.argmax(A2,axis=0)
            accuracy = np.mean(Y_pred == Y) * 100 
            accuracy_list.append(accuracy)
            print(f"Accuracy after iteration {i}: {accuracy}")
    return W1,B1,W2,B2,loss_list,accuracy_list
    