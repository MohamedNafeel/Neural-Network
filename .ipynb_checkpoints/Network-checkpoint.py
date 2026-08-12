import numpy as np 
import pandas as pd 
from matplotlib import pyplot as plt 


data = pd.read_csv('train.csv')

data = np.array(data)
 
print(data)
m,n = data.shape
np.random.shuffle(data)