"""Reverse mode differentiation without external autodiff libraries."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_recording = ContextVar("recording", default=True)


def is_grad_enabled():
    return _recording.get()


@contextmanager
def no_grad():
    """Temporarily evaluate without constructing a calculation graph."""
    token = _recording.set(False)
    try:
        yield
    finally:
        _recording.reset(token)


def unbroadcast(gradient, shape):
    """Sum broadcast dimensions to return exactly the operand's shape."""
    gradient = np.asarray(gradient, dtype=np.float64)
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient.reshape(shape)


def topological_sort(output):
    """Iterative postorder: shared nodes are visited by identity only once."""
    seen, order = set(), []
    stack = [(output, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((parent, False) for parent in reversed(node._prev))
    return order


def backward(output, seed=None):
    """Reset intermediate gradients; accumulate leaf gradients across calls."""
    if not output.requires_grad:
        raise ValueError("backward requires a gradient-tracking output")
    if seed is None:
        if output.shape != ():
            raise ValueError("non-scalar outputs require an explicit same-shape seed")
        seed = np.ones_like(output.data)
    else:
        seed = np.asarray(seed, dtype=np.float64)
        if seed.shape != output.shape:
            raise ValueError("seed shape must equal output shape")
    order = topological_sort(output)
    for node in order:
        if node._prev:
            node.grad = np.zeros_like(node.data)
    if output._prev:
        output.grad = seed.copy()
    else:
        output._accumulate(seed)
    for node in reversed(order):
        node._backward()
