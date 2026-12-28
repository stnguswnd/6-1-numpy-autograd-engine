"""Gradient descent with in-place NumPy updates outside the graph."""
import numpy as np


class SGD:
    def __init__(self, parameters, lr=0.01):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("learning rate must be positive and finite")
        self.parameters = list(dict.fromkeys(parameters))
        self.lr = lr

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()

    def step(self):
        for parameter in self.parameters:
            if parameter.grad is not None:
                parameter.data -= self.lr * parameter.grad
