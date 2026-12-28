"""Stable logits losses. Targets are fixed labels, not trainable tensors."""
import numpy as np

from core.tensor import Tensor
from .layers import Module


def _targets(targets):
    if isinstance(targets, Tensor):
        if targets.requires_grad:
            raise ValueError("targets must not require gradients")
        targets = targets.data
    return np.asarray(targets)


def bce_with_logits(logits, targets):
    logits = Tensor._coerce(logits)
    targets = np.asarray(_targets(targets), dtype=np.float64)
    if targets.shape != logits.shape or targets.size == 0:
        raise ValueError("binary targets must have the non-empty logits shape")
    if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 1)):
        raise ValueError("binary targets must be finite and in [0, 1]")
    data = np.mean(np.logaddexp(0, logits.data) - targets * logits.data)
    positive = logits.data >= 0
    probability = np.empty_like(logits.data)
    probability[positive] = 1 / (1 + np.exp(-logits.data[positive]))
    tmp = np.exp(logits.data[~positive])
    probability[~positive] = tmp / (1 + tmp)
    return Tensor._result(data, (logits,), lambda g: logits._accumulate(
        g * (probability - targets) / targets.size))


def cross_entropy(logits, targets):
    logits = Tensor._coerce(logits)
    labels = _targets(targets)
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError("cross entropy expects nonempty (batch, classes>=2) logits")
    if labels.shape != (logits.shape[0],):
        raise ValueError("class labels must have shape (batch,)")
    if not np.isfinite(labels).all() or np.any(labels != np.floor(labels)):
        raise ValueError("class labels must be finite integers")
    labels = labels.astype(np.int64)
    if np.any((labels < 0) | (labels >= logits.shape[1])):
        raise ValueError("class label outside logits class range")
    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    sums = exps.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    data = np.mean(np.log(sums[:, 0]) - shifted[np.arange(n), labels])
    derivative = exps / sums
    derivative[np.arange(n), labels] -= 1
    derivative /= n
    return Tensor._result(data, (logits,), lambda g: logits._accumulate(g * derivative))


class BCEWithLogits(Module):
    def forward(self, logits, targets):
        return bce_with_logits(logits, targets)


class CrossEntropy(Module):
    def forward(self, logits, targets):
        return cross_entropy(logits, targets)
