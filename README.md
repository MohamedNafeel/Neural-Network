# Neural Network From Scratch

> **Understanding the machinery behind neural networks by building one from the ground up.**

A fully connected neural network built from scratch using **Python and NumPy** to classify handwritten digits from the MNIST dataset.

This project intentionally avoids high-level deep learning frameworks such as **PyTorch and TensorFlow**. Every major component of the learning process — from parameter initialization and forward propagation to loss calculation, backpropagation, gradient computation, and gradient descent — is implemented manually.

The goal is not simply to make a model that predicts digits.

The goal is to understand **why it works**.

---

## Motivation

Modern deep learning frameworks make building neural networks incredibly powerful and accessible.

With a few lines of PyTorch, we can define a model, calculate a loss, call `backward()`, and update the parameters.

But that convenience creates an important question:

> **What is actually happening inside the network?**

What does a weight represent?

Why does every neuron have a bias?

How does an error at the output layer travel backward through the network?

Why do we need gradients?

Why does gradient descent change the weights?

Why does ReLU need a derivative?

Why does the transpose appear in the weight-gradient equation?

Why do we divide the gradients by `m`?

Instead of treating these operations as abstractions provided by a library, I wanted to understand the underlying mathematics and implement the entire training process myself.

This project is my attempt to go one level deeper.

Rather than starting with a framework and learning *how to use* neural networks, I wanted to first understand **how neural networks learn**.

---

# Project Objective

The objective of this project is to implement a working neural network capable of classifying handwritten digits while manually implementing the fundamental mechanics of neural-network training.

The project focuses on understanding:

- Neural network architecture
- Weights and biases
- Matrix multiplication
- Activation functions
- Forward propagation
- Loss functions
- Gradients
- Backpropagation
- Chain rule
- Gradient descent
- Parameter optimization
- Vectorized computation
- Training and validation

---

# Architecture

The current architecture is:

```text
                    MNIST IMAGE
                     28 × 28
                        │
                        ▼
                 784 Input Features
                        │
                        ▼
              ┌─────────────────────┐
              │   Hidden Layer 1    │
              │     10 Neurons      │
              │        ReLU         │
              └─────────────────────┘
                        │
                        ▼
              ┌─────────────────────┐
              │    Output Layer     │
              │     10 Neurons      │
              │      Softmax        │
              └─────────────────────┘
                        │
                        ▼
                  Digit Prediction
                  0 1 2 3 4 5 6 7 8 9


Technology Stack:
    Core
    Python
    NumPy
    Pandas
    Matplotlib
Dataset :
    MNIST handwritten digit dataset
Intentionally NOT Used: 
    PyTorch
    TensorFlow
    Keras
    Scikit-learn
    Automatic differentiation frameworks

The purpose of avoiding deep-learning frameworks is intentional.

The network is built at a lower level so that the mathematical operations behind modern neural networks remain visible.


Training and Validation:

    The dataset is separated into training and validation data.

    Training data

    Used to update:

    Weights
    Biases
    Validation data

    Used to determine whether the trained network generalizes to data that was not used during parameter updates.

    The validation data therefore provides a better indication of whether the network has actually learned useful patterns rather than simply memorizing the training examples.


What I Wanted to Understand:

    This project was not primarily about achieving the highest possible MNIST accuracy.

    The more important objective was understanding the mechanics behind the model.

    By building the network manually, I wanted to understand:

    Why a neuron needs weights
    Why a neuron has a bias
    How matrix multiplication represents connections between layers
    How activations transform information
    How a prediction becomes a loss
    How the loss becomes a gradient
    How backpropagation applies the chain rule
    Why gradients have specific matrix shapes
    Why transposes appear in gradient calculations
    Why biases are handled differently from weights
    Why gradients are averaged across examples
    How gradient descent actually changes parameters
    How a network gradually learns useful representations

    These concepts form the foundation for much larger architectures.


References & Further Reading : 

    The project is based on fundamental concepts from:

    Deep Learning — Ian Goodfellow, Yoshua Bengio, Aaron Courville
    Neural Networks and Deep Learning — Michael Nielsen
    CS231n: Convolutional Neural Networks for Visual Recognition — Stanford University
    NumPy Documentation
    PyTorch Documentation
    MNIST Database

    These resources are useful for going deeper into the mathematics and implementation of neural networks.



This project will continue to evolve as the implementation becomes more advanced and additional experiments are performed.

The current implementation represents the foundational stage of a broader journey into understanding and building intelligent systems.