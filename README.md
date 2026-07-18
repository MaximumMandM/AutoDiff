# Automatic Differentiation Engine from Scratch

A lightweight implementation of a **reverse-mode automatic differentiation (autograd) engine** built entirely from scratch using **NumPy**. The project recreates the fundamental mechanism behind modern deep learning frameworks such as PyTorch by dynamically constructing computational graphs and automatically computing gradients through backpropagation.

To validate the implementation, the autograd engine is integrated into a minimal neural network framework capable of training a Multi-Layer Perceptron (MLP) on the Spiral Dataset using gradient-based optimization.

---

## Features

### Automatic Differentiation
- Reverse-mode automatic differentiation
- Dynamic computational graph construction
- Automatic gradient computation
- Gradient accumulation
- Topological graph traversal
- Chain rule implementation

### Tensor Operations
- Addition
- Subtraction
- Element-wise multiplication
- Matrix multiplication
- Division
- Summation
- Broadcasting support
- ReLU activation

### Neural Network Components
- Tensor abstraction with gradient tracking
- Base `Module` class
- Fully Connected (`Linear`) layer
- ReLU activation layer
- Parameter management

### Optimization
- Stochastic Gradient Descent (SGD)

### Loss Function
- Cross Entropy Loss with integrated Softmax

### Visualization
- Spiral dataset generation
- Decision boundary visualization
- Training animation

---

# Project Structure

```
.
├── tensor.py          # Tensor implementation and autograd engine
├── function.py        # Differentiable operations
├── module.py          # Neural network modules
├── optimizer.py       # SGD optimizer
├── example.py         # Training example
├── decision_boundary_evolution.gif
└── README.md
```

---

# How It Works

The project implements **reverse-mode automatic differentiation**, the same technique used in modern deep learning libraries.

### 1. Forward Pass

Each mathematical operation creates a new tensor while recording:

- Parent tensors
- Forward operation
- Local backward function

These form a **dynamic computational graph**.

---

### 2. Computational Graph

As computations are performed, a directed acyclic graph (DAG) is constructed automatically.

For example,

```
a ----\
       *
b ----/ \
         +
c -------/
```

Every node stores the information required to compute gradients during backpropagation.

---

### 3. Backward Pass

Calling

```python
loss.backward()
```

performs:

- Topological sorting of the graph
- Reverse traversal
- Chain rule application
- Gradient accumulation for every tensor

---

### 4. Parameter Update

The computed gradients are used by the SGD optimizer to update model parameters:

```
θ ← θ − η ∇θL
```

---

# Demonstration

The implemented autograd engine is evaluated by training a Multi-Layer Perceptron on the classic **3-Class Spiral Dataset**, a nonlinear classification benchmark.

Training pipeline:

1. Generate Spiral Dataset
2. Forward propagation
3. Compute Cross Entropy Loss
4. Automatic backpropagation
5. SGD parameter update
6. Repeat until convergence

The learned decision boundary demonstrates that the implemented automatic differentiation engine correctly computes gradients required for neural network optimization.

---

# Example

```python
x = Tensor([[1.0, 2.0]], requires_grad=True)

y = model(x)

loss = criterion(y, target)

loss.backward()

optimizer.step()
```

No gradients are manually derived or implemented for the model. The autograd engine computes them automatically.

---

# Technologies

- Python
- NumPy
- Matplotlib

---

# Educational Objectives

This project was developed to gain a deeper understanding of the internal mechanics of modern deep learning frameworks by implementing their most fundamental component from scratch.

Topics covered include:

- Reverse-mode automatic differentiation
- Computational graphs
- Chain rule
- Backpropagation
- Neural network training
- Gradient-based optimization

---

# Future Improvements

- Additional differentiable operations
- Sigmoid and Tanh activations
- Adam optimizer
- Batch Normalization
- Dropout
- Convolutional layers
- Higher-order gradients
- GPU acceleration
- Model serialization

---

# License

This project was developed for educational purposes as part of a university deep learning assignment.
