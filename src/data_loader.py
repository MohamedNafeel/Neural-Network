
import numpy as np
import pandas as pd


def load_data():
    data = pd.read_csv('train.csv')
    #Transfer all the data into an Array Matrix 
    data = np.array(data)
    
    #Get the Shape of the Matrix 
    m,n = data.shape
    print(m,n)
    #Right now the rows Represent the number of images
    #Hence we cant Arrange them in sorting orders because then model will not learn effieciently
    np.random.shuffle(data)

    #Validation Data Set 
    Data_dev = data[0:1000].T
    Y_dev = Data_dev[0]
    X_Dev = Data_dev[1:n]
    X_dev = X_Dev/255.0


    #Set the Training Data Set

    Data_train = data[1000:m].T
    Y_train = Data_train[0,:]
    X_train = Data_train[1:n,:]
    X_train = X_train/255.0
    return X_train , Y_train , X_dev , Y_dev , m , n
