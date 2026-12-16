"""Probability calibration from scratch: Platt scaling and temperature scaling.

Fit on a held-out calibration split only; never on test data.
"""
from __future__ import annotations
import numpy as np
from .models import sigmoid


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class PlattScaler:
    """p_cal = sigmoid(a * logit(p) + b), fit by Newton iterations."""

    def fit(self, p, y):
        z = _logit(np.asarray(p, float))
        y = np.asarray(y, float)
        a, b = 1.0, 0.0
        for _ in range(100):
            q = sigmoid(a * z + b)
            g = np.array([np.sum((q - y) * z), np.sum(q - y)])
            w = q * (1 - q) + 1e-9
            H = np.array([[np.sum(w * z * z), np.sum(w * z)],
                          [np.sum(w * z), np.sum(w)]]) + 1e-6 * np.eye(2)
            step = np.linalg.solve(H, g)
            a -= step[0]; b -= step[1]
            if np.max(np.abs(step)) < 1e-10:
                break
        self.a, self.b = float(a), float(b)
        return self

    def predict(self, p):
        return sigmoid(self.a * _logit(np.asarray(p, float)) + self.b)


class TemperatureScaler:
    """p_cal = sigmoid(logit(p) / T), T fit by ternary search on log-loss."""

    def fit(self, p, y):
        z = _logit(np.asarray(p, float)); y = np.asarray(y, float)

        def nll(logT):
            q = np.clip(sigmoid(z / np.exp(logT)), 1e-12, 1 - 1e-12)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        lo, hi = -2.0, 2.0
        for _ in range(80):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if nll(m1) < nll(m2):
                hi = m2
            else:
                lo = m1
        self.T = float(np.exp((lo + hi) / 2))
        return self

    def predict(self, p):
        return sigmoid(_logit(np.asarray(p, float)) / self.T)
