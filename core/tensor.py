"""Small float64 Tensor with NumPy forward kernels and explicit derivatives.

Leaf gradients accumulate until zero_grad(). Each backward clears the graph's
intermediate gradients first, making repeated traversal safe. Mutating data
between forward and backward is unsupported; optimizers update after backward.
"""
import numpy as np

from .autograd import backward, is_grad_enabled, unbroadcast


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self._prev = ()
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self):
        return self.transpose()

    def __repr__(self):
        return f"Tensor({self.data!r}, requires_grad={self.requires_grad})"

    def item(self):
        return self.data.item()

    @staticmethod
    def _coerce(value):
        return value if isinstance(value, Tensor) else Tensor(value)

    @staticmethod
    def _result(data, parents, derivative):
        track = is_grad_enabled() and any(p.requires_grad for p in parents)
        result = Tensor(data, requires_grad=track)
        if track:
            result._prev = tuple(parents)
            result._backward = lambda: derivative(result.grad)
        return result

    def _accumulate(self, gradient):
        if not self.requires_grad:
            return
        gradient = np.asarray(gradient, dtype=np.float64)
        if gradient.shape != self.shape:
            raise ValueError(f"gradient {gradient.shape} != tensor {self.shape}")
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += gradient

    def backward(self, seed=None):
        backward(self, seed)

    def zero_grad(self):
        self.grad = None

    def detach(self):
        return Tensor(self.data.copy())

    def __add__(self, other):
        other = self._coerce(other)

        def derivative(g):
            self._accumulate(unbroadcast(g, self.shape))
            other._accumulate(unbroadcast(g, other.shape))

        return self._result(self.data + other.data, (self, other), derivative)

    __radd__ = __add__

    def __neg__(self):
        return self._result(-self.data, (self,), lambda g: self._accumulate(-g))

    def __sub__(self, other):
        return self + (-self._coerce(other))

    def __rsub__(self, other):
        return self._coerce(other) + (-self)

    def __mul__(self, other):
        other = self._coerce(other)

        def derivative(g):
            self._accumulate(unbroadcast(g * other.data, self.shape))
            other._accumulate(unbroadcast(g * self.data, other.shape))

        return self._result(self.data * other.data, (self, other), derivative)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._coerce(other)

        def derivative(g):
            self._accumulate(unbroadcast(g / other.data, self.shape))
            other._accumulate(unbroadcast(-g * self.data / other.data**2, other.shape))

        return self._result(self.data / other.data, (self, other), derivative)

    def __rtruediv__(self, other):
        return self._coerce(other) / self

    def __pow__(self, exponent):
        if not np.isscalar(exponent):
            raise TypeError("only scalar constant exponents are supported")
        if exponent == 0:
            return self._result(np.ones_like(self.data), (self,),
                                lambda g: self._accumulate(np.zeros_like(self.data)))
        return self._result(
            self.data**exponent, (self,),
            lambda g: self._accumulate(g * exponent * self.data**(exponent - 1)),
        )

    def __matmul__(self, other):
        other = self._coerce(other)
        if self.ndim == 0 or other.ndim == 0:
            raise ValueError("matmul requires at least one dimension")
        a = self.data[np.newaxis, :] if self.ndim == 1 else self.data
        b = other.data[:, np.newaxis] if other.ndim == 1 else other.data

        def derivative(g):
            if self.ndim == 1 and other.ndim == 1:
                gp = np.asarray(g).reshape(1, 1)
            elif self.ndim == 1:
                gp = np.expand_dims(g, -2)
            elif other.ndim == 1:
                gp = np.expand_dims(g, -1)
            else:
                gp = g
            da = gp @ np.swapaxes(b, -1, -2)
            db = np.swapaxes(a, -1, -2) @ gp
            if self.ndim == 1:
                da = np.squeeze(da, axis=-2)
            if other.ndim == 1:
                db = np.squeeze(db, axis=-1)
            self._accumulate(unbroadcast(da, self.shape))
            other._accumulate(unbroadcast(db, other.shape))

        return self._result(self.data @ other.data, (self, other), derivative)

    def __rmatmul__(self, other):
        return self._coerce(other) @ self

    def sum(self, axis=None, keepdims=False):
        # NumPy permits scalar.sum(axis=0/-1); validate before normalizing.
        data = self.data.sum(axis=axis, keepdims=keepdims)
        if self.ndim == 0:
            axes = ()
        elif axis is None:
            axes = tuple(range(self.ndim))
        elif isinstance(axis, tuple):
            axes = tuple(a % self.ndim for a in axis)
        else:
            axes = (axis % self.ndim,)

        def derivative(g):
            if not keepdims:
                for a in sorted(axes):
                    g = np.expand_dims(g, a)
            self._accumulate(np.broadcast_to(g, self.shape))

        return self._result(data, (self,), derivative)

    def mean(self, axis=None, keepdims=False):
        if axis is None or self.ndim == 0:
            count = self.data.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            count = int(np.prod([self.shape[a] for a in axes]))
        if count == 0:
            raise ValueError("mean of an empty reduction is undefined")
        return self.sum(axis=axis, keepdims=keepdims) / count

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return self._result(self.data.reshape(shape), (self,),
                            lambda g: self._accumulate(g.reshape(self.shape)))

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        if not axes or axes == (None,):
            axes = tuple(reversed(range(self.ndim)))
        normalized = tuple(a % self.ndim for a in axes) if self.ndim else ()
        inverse = tuple(np.argsort(normalized))
        return self._result(self.data.transpose(axes), (self,),
                            lambda g: self._accumulate(g.transpose(inverse)))

    def exp(self):
        data = np.exp(self.data)
        return self._result(data, (self,), lambda g: self._accumulate(g * data))

    def log(self):
        return self._result(np.log(self.data), (self,),
                            lambda g: self._accumulate(g / self.data))

    def relu(self):
        return self._result(np.maximum(self.data, 0), (self,),
                            lambda g: self._accumulate(g * (self.data > 0)))

    def sigmoid(self):
        data = np.empty_like(self.data)
        positive = self.data >= 0
        data[positive] = 1 / (1 + np.exp(-self.data[positive]))
        neg_exp = np.exp(self.data[~positive])
        data[~positive] = neg_exp / (1 + neg_exp)
        return self._result(data, (self,),
                            lambda g: self._accumulate(g * data * (1 - data)))

    def softmax(self, axis=-1):
        data = np.exp(self.data - self.data.max(axis=axis, keepdims=True))
        data /= data.sum(axis=axis, keepdims=True)
        return self._result(data, (self,), lambda g: self._accumulate(
            data * (g - (g * data).sum(axis=axis, keepdims=True))))
