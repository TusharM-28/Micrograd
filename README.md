# Micrograd

A tiny automatic differentiation engine built from scratch in Python, inspired by [Andrej Karpathy's Micrograd](https://github.com/karpathy/micrograd).

The objective of this project is to understand how automatic differentiation and backpropagation work internally by implementing the fundamental concepts ourselves.

## What is Micrograd?

Micrograd is a small automatic differentiation engine that tracks mathematical operations and automatically calculates their derivatives (gradients).

Instead of simply calculating a final numerical result, it keeps track of how that result was produced by building a **computational graph**.

It then uses **backpropagation** and the chain rule to calculate gradients with respect to the input values.

## Why do we need it?

Neural networks learn by adjusting their weights and biases to reduce prediction errors.

But how does a neural network know which parameters to change and by how much?

It uses gradients to understand how changing each parameter affects the final error.

Calculating these derivatives manually becomes impractical when a neural network contains thousands or millions of parameters.

Automatic differentiation makes this process efficient by tracking operations and applying the chain rule automatically.

Micrograd helps us understand the mechanism behind this process on a small scale.

## Mathematics Behind Micrograd

The central mathematical concept behind Micrograd is the **chain rule of differentiation**.

### 1. Derivatives

A derivative measures how the output of a function changes when its input changes.

Consider the function:

```math
f(x) = x^2
```

Its derivative is:

```math
\frac{df}{dx} = 2x
```

At $x = 3$:

```math
\frac{df}{dx} = 6
```

This means that around $x = 3$, a small change in the input produces approximately six times that change in the output.

### 2. Computational Graphs

A computational graph represents a mathematical expression as nodes connected through operations.

For example:

```math
L = (a + b) \times c
```

The graph represents how the input values contribute to the final output.

Each node stores:

- `data` – the numerical value.
- `grad` – the gradient of the final output with respect to that value.
- `_prev` – the previous values involved in the operation.
- `_op` – the operation that produced the value.
- `_backward` – the function used to propagate gradients backwards.

This structure allows us to track how the final result depends on every input.

### 3. The Chain Rule

The chain rule allows us to calculate derivatives of composite functions.

Suppose:

```math
z = x + y
```

And:

```math
L = z^2
```

Using the chain rule:

```math
\frac{\partial L}{\partial x} = \frac{dL}{dz} \cdot \frac{\partial z}{\partial x}
```

Since:

```math
\frac{dL}{dz} = 2z
```

And:

```math
\frac{\partial z}{\partial x} = 1
```

We get:

```math
\frac{\partial L}{\partial x} = 2z
```

Similarly:

```math
\frac{\partial L}{\partial y} = 2z
```

Micrograd automates these calculations by traversing the computational graph backwards.

### 4. Backpropagation

Backpropagation calculates gradients by moving backwards from the final output towards the input values.

The final output is initially assigned a gradient of 1:

```math
\frac{dL}{dL} = 1
```

Then, gradients are propagated backwards through each operation using the chain rule.

This gives us the derivative of the final output with respect to every input.

These gradients are what neural networks use to update their weights and biases during training.

## Implementation

The project uses a custom Python class called `Value` to represent scalar values.

Every mathematical operation creates a new `Value` object while keeping track of the previous values involved.

The implementation supports:

- Addition and subtraction
- Multiplication and division
- Power operations
- Negation
- Hyperbolic tangent (`tanh`)
- Automatic gradient calculation using `backward()`

The `backward()` method performs the following steps:

1. Builds a topological ordering of the computational graph.
2. Assigns a gradient of 1 to the final output.
3. Traverses the graph in reverse topological order.
4. Applies the chain rule at every operation.
5. Accumulates gradients when multiple paths contribute to the same variable.

Graphviz is also used to visualize computational graphs and understand how values and gradients flow through the operations.

## What I Learned

### Python Concepts

- Object-oriented programming and custom classes.
- Operator overloading using special methods (dunder methods).
- Lambda functions and closures.
- Sets, tuples, and object references.
- Recursion and graph traversal.

### Mathematics and Deep Learning

- Derivatives and partial derivatives.
- The chain rule of differentiation.
- Computational graphs.
- Local gradients and gradient accumulation.
- Reverse-mode automatic differentiation.
- Backpropagation.

Most importantly, I understood that backpropagation is not magic. It is the systematic application of the chain rule across a computational graph.

Building this project helped me understand what happens behind the scenes when a neural network learns.

## Technologies Used

- Python 3
- Google Colab / Jupyter Notebook
- Graphviz

## Run the Project

You can view the notebook on GitHub or open it directly in Google Colab.

- [View Notebook on GitHub](https://github.com/TusharM-28/Micrograd/blob/main/Micrograd.ipynb)
- [Open in Google Colab](https://colab.research.google.com/github/TusharM-28/Micrograd/blob/main/Micrograd.ipynb)

To run locally:

```bash
git clone https://github.com/TusharM-28/Micrograd.git
cd Micrograd
pip install graphviz notebook
jupyter notebook
```

Note: Graphviz also requires its system executable to be installed for computational graph visualization.

---

*Built from scratch to understand the mathematics and mechanisms behind automatic differentiation and neural network learning.*
