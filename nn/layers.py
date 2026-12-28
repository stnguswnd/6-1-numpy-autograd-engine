"""Composable layers using the small Tensor engine."""
import numpy as np

from core.tensor import Tensor
from .init import initialize


class Module:
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self):
        """Discover nested trainable tensors once, including shared weights."""
        found, visited = [], set()

        def visit(value):
            if id(value) in visited:
                return
            visited.add(id(value))
            if isinstance(value, Tensor) and value.requires_grad:
                found.append(value)
            elif isinstance(value, Module):
                for child in vars(value).values():
                    visit(child)
            elif isinstance(value, dict):
                for child in value.values():
                    visit(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    visit(child)

        visit(self)
        return found

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.zero_grad()


class Sequential(Module):
    def __init__(self, *layers):
        if len(layers) == 1 and isinstance(layers[0], (list, tuple)):
            layers = tuple(layers[0])
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Linear(Module):
    def __init__(self, in_features, out_features, init="he", rng=None, seed=None):
        if rng is not None and seed is not None:
            raise ValueError("pass rng or seed, not both")
        if rng is None:
            rng = np.random.default_rng(seed)
        self.W = Tensor(initialize(in_features, out_features, init, rng), True)
        self.b = Tensor(np.zeros(out_features), True)

    @property
    def weight(self):
        return self.W

    @property
    def bias(self):
        return self.b

    def forward(self, x):
        return Tensor._coerce(x) @ self.W + self.b


class ReLU(Module):
    def forward(self, x):
        return Tensor._coerce(x).relu()


class Sigmoid(Module):
    def forward(self, x):
        return Tensor._coerce(x).sigmoid()


class Softmax(Module):
    def __init__(self, axis=-1):
        self.axis = axis

    def forward(self, x):
        return Tensor._coerce(x).softmax(self.axis)
