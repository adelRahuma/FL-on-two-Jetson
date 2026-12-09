"""Dependency-light workload: softmax regression on synthetic data.

Use it for (a) smoke tests and (b) the model-size sweep: the crypto overhead
depends on the number of bytes per update, so `--dim` gives a clean size knob
(update size is about dim * classes * 4 bytes).
"""
from __future__ import annotations

import numpy as np

CLASSES = 10


def _make_data(dim: int, n: int, seed: int):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(12345).normal(0, 1, size=(CLASSES, dim)).astype(np.float32)
    y = rng.integers(0, CLASSES, size=n)
    x = centers[y] + rng.normal(0, 3.0, size=(n, dim)).astype(np.float32)
    return x.astype(np.float32), y


class NumpyTask:
    def __init__(self, dim: int = 784, n_train: int = 2000, partition: int = 0, seed: int = 0):
        self.dim = dim
        self.x, self.y = _make_data(dim, n_train, seed=1000 + partition + seed)
        self.x_test, self.y_test = _make_data(dim, 1000, seed=999)

    def init_weights(self) -> list[np.ndarray]:
        return [np.zeros((self.dim, CLASSES), np.float32), np.zeros((CLASSES,), np.float32)]

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def train(self, weights, epochs: int = 1, lr: float = 0.05, batch: int = 64):
        w, b = [a.copy() for a in weights]
        n = len(self.x)
        rng = np.random.default_rng()
        for _ in range(epochs):
            idx = rng.permutation(n)
            for i in range(0, n, batch):
                j = idx[i : i + batch]
                xb, yb = self.x[j], self.y[j]
                p = self._softmax(xb @ w + b)
                p[np.arange(len(j)), yb] -= 1.0
                p /= len(j)
                w -= lr * (xb.T @ p)
                b -= lr * p.sum(axis=0)
        return [w.astype(np.float32), b.astype(np.float32)], n

    def evaluate(self, weights):
        w, b = weights
        p = self._softmax(self.x_test @ w + b)
        loss = float(-np.log(p[np.arange(len(self.y_test)), self.y_test] + 1e-12).mean())
        acc = float((p.argmax(axis=1) == self.y_test).mean())
        return loss, acc
