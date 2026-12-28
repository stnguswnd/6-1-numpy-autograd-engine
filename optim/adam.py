"""Adam with independent moment buffers and step counters per parameter."""
import numpy as np

from .sgd import SGD


class Adam(SGD):
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(parameters, lr)
        if len(betas) != 2 or any(not (0 <= b < 1) for b in betas):
            raise ValueError("betas must be in [0, 1)")
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.betas, self.eps = betas, eps
        self.state = {p: {"m": np.zeros_like(p.data), "v": np.zeros_like(p.data), "t": 0}
                      for p in self.parameters}
        self.t = 0

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            state = self.state[parameter]
            state["t"] += 1
            state["m"] *= b1
            state["m"] += (1 - b1) * parameter.grad
            state["v"] *= b2
            state["v"] += (1 - b2) * parameter.grad**2
            mh = state["m"] / (1 - b1**state["t"])
            vh = state["v"] / (1 - b2**state["t"])
            parameter.data -= self.lr * mh / (np.sqrt(vh) + self.eps)
