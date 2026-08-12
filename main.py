from matplotlib import pyplot as plt 
from src.train import gradient_descent 
from src.data_loader import load_data 
from src.network import predict 
def main():
    X_train , Y_train , X_dev , Y_dev , m , n = load_data()
    W1, B1, W2, B2, loss_list, accuracy_list = gradient_descent(X_train, Y_train, learning_rate=0.2, epochs=1000)

# Now test on a dev example using the TRAINED weights
    print(f"Predicted Label: {predict(W1, B1, W2, B2, X_dev[:, 0:1])}")
    print(f"Actual Label: {Y_dev[0]}")


    image_array = X_dev[:, 0].reshape((28, 28)) * 255
    plt.imshow(image_array, cmap='gray')
    plt.show()
    
if __name__ == "__main__":
    main()