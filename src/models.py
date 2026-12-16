"""Models implemented from scratch in NumPy (no sklearn / torch dependency).

- LogisticRegressionGD: standardized features, L2, Adam.
- MLP: 2 hidden layers, ReLU, dropout-free, Adam, early stopping on val AUC.
- HistGBM: histogram gradient boosting with depth-limited regression trees.
"""
from __future__ import annotations
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class Standardizer:
    def fit(self, X):
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-9
        return self
    def transform(self, X):
        return (X - self.mu) / self.sd


class LogisticRegressionGD:
    def __init__(self, lr=0.05, epochs=300, l2=1e-4, seed=0):
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.sc = Standardizer().fit(X)
        Xs = self.sc.transform(X)
        n, d = Xs.shape
        w = rng.normal(0, 0.01, d); b = 0.0
        mw, vw = np.zeros(d), np.zeros(d); mb, vb = 0.0, 0.0
        for t in range(1, self.epochs + 1):
            p = sigmoid(Xs @ w + b)
            g = (p - y) / n
            gw = Xs.T @ g + self.l2 * w; gb = g.sum()
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw ** 2
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
            w -= self.lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= self.lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
        self.w, self.b = w, b
        return self

    def predict_proba(self, X):
        return sigmoid(self.sc.transform(X) @ self.w + self.b)


class MLP:
    def __init__(self, hidden=(64, 32), lr=2e-3, epochs=60, batch=512,
                 wd=1e-4, seed=0, patience=8, task="clf"):
        self.hidden, self.lr, self.epochs = hidden, lr, epochs
        self.batch, self.wd, self.seed, self.patience = batch, wd, seed, patience
        self.task = task  # "clf" (log-loss) or "reg" (MSE on standardized y)

    def _init(self, d, rng):
        dims = [d, *self.hidden, 1]
        self.W = [rng.normal(0, np.sqrt(2 / dims[i]), (dims[i], dims[i + 1]))
                  for i in range(len(dims) - 1)]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]

    def _forward(self, X):
        acts = [X]; pre = []
        h = X
        for i in range(len(self.W) - 1):
            z = h @ self.W[i] + self.b[i]; pre.append(z)
            h = np.maximum(z, 0); acts.append(h)
        z = h @ self.W[-1] + self.b[-1]; pre.append(z)
        return z.ravel(), acts, pre

    def fit(self, X, y, Xv=None, yv=None):
        from .metrics import auc
        rng = np.random.default_rng(self.seed)
        self.sc = Standardizer().fit(X)
        Xs = self.sc.transform(X)
        Xvs = self.sc.transform(Xv) if Xv is not None else None
        if self.task == "reg":
            self.y_mu, self.y_sd = float(np.mean(y)), float(np.std(y) + 1e-9)
            y = (np.asarray(y, float) - self.y_mu) / self.y_sd
            if yv is not None:
                yv = (np.asarray(yv, float) - self.y_mu) / self.y_sd
        self._init(X.shape[1], rng)
        mW = [np.zeros_like(w) for w in self.W]; vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(b) for b in self.b]; vb = [np.zeros_like(b) for b in self.b]
        best, best_state, bad, t = -1.0, None, 0, 0
        n = len(Xs)
        for ep in range(self.epochs):
            idx = rng.permutation(n)
            for s in range(0, n, self.batch):
                t += 1
                bi = idx[s:s + self.batch]
                xb, yb = Xs[bi], y[bi].astype(float)
                z, acts, pre = self._forward(xb)
                if self.task == "reg":
                    dz = ((z - yb) / len(bi)).reshape(-1, 1)
                else:
                    dz = ((sigmoid(z) - yb) / len(bi)).reshape(-1, 1)
                gW = [None] * len(self.W); gb = [None] * len(self.b)
                for i in reversed(range(len(self.W))):
                    gW[i] = acts[i].T @ dz + self.wd * self.W[i]
                    gb[i] = dz.sum(0)
                    if i > 0:
                        dz = (dz @ self.W[i].T) * (pre[i - 1] > 0)
                for i in range(len(self.W)):
                    mW[i] = 0.9 * mW[i] + 0.1 * gW[i]
                    vW[i] = 0.999 * vW[i] + 0.001 * gW[i] ** 2
                    mb[i] = 0.9 * mb[i] + 0.1 * gb[i]
                    vb[i] = 0.999 * vb[i] + 0.001 * gb[i] ** 2
                    self.W[i] -= self.lr * (mW[i] / (1 - 0.9 ** t)) / (np.sqrt(vW[i] / (1 - 0.999 ** t)) + 1e-8)
                    self.b[i] -= self.lr * (mb[i] / (1 - 0.9 ** t)) / (np.sqrt(vb[i] / (1 - 0.999 ** t)) + 1e-8)
            if Xvs is not None:
                if self.task == "reg":
                    score = -float(np.mean((self._forward(Xvs)[0] - yv) ** 2))
                else:
                    pv = sigmoid(self._forward(Xvs)[0])
                    score = auc(yv, pv)
                if score > best + 1e-5:
                    best, bad = score, 0
                    best_state = ([w.copy() for w in self.W], [b.copy() for b in self.b])
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.W, self.b = best_state
        self.best_val_auc = best
        return self

    def predict_proba(self, X):
        return sigmoid(self._forward(self.sc.transform(X))[0])

    def predict(self, X):
        """Regression output in original y units (task='reg')."""
        return self._forward(self.sc.transform(X))[0] * self.y_sd + self.y_mu


class _Tree:
    __slots__ = ("feat", "thr", "left", "right", "value")

    def __init__(self):
        self.feat = -1; self.thr = 0.0
        self.left = None; self.right = None; self.value = 0.0


class HistGBM:
    """Histogram gradient boosting for binary log-loss (from scratch)."""

    def __init__(self, n_trees=350, lr=0.06, max_depth=3, min_leaf=40,
                 n_bins=32, subsample=0.8, seed=0):
        self.n_trees, self.lr, self.max_depth = n_trees, lr, max_depth
        self.min_leaf, self.n_bins, self.subsample, self.seed = min_leaf, n_bins, subsample, seed

    def _bin(self, X, fit=False):
        if fit:
            self.edges = []
            for j in range(X.shape[1]):
                qs = np.quantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1])
                self.edges.append(np.unique(qs))
        B = np.empty(X.shape, dtype=np.int32)
        for j in range(X.shape[1]):
            B[:, j] = np.searchsorted(self.edges[j], X[:, j])
        return B

    def _build(self, B, g, h, idx, depth):
        node = _Tree()
        G, H = g[idx].sum(), h[idx].sum()
        node.value = -G / (H + 1.0)
        if depth >= self.max_depth or len(idx) < 2 * self.min_leaf:
            return node
        best_gain, best = 0.0, None
        base = G * G / (H + 1.0)
        for j in range(B.shape[1]):
            bj = B[idx, j]
            nb = bj.max() + 1
            if nb < 2:
                continue
            gs = np.bincount(bj, weights=g[idx], minlength=nb)
            hs = np.bincount(bj, weights=h[idx], minlength=nb)
            cs = np.bincount(bj, minlength=nb)
            Gl, Hl, Cl = np.cumsum(gs)[:-1], np.cumsum(hs)[:-1], np.cumsum(cs)[:-1]
            Gr, Hr, Cr = G - Gl, H - Hl, len(idx) - Cl
            ok = (Cl >= self.min_leaf) & (Cr >= self.min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, Gl ** 2 / (Hl + 1.0) + Gr ** 2 / (Hr + 1.0) - base, -np.inf)
            k = int(np.argmax(gain))
            if gain[k] > best_gain:
                best_gain, best = float(gain[k]), (j, k)
        if best is None:
            return node
        j, k = best
        node.feat, node.thr = j, k
        left = idx[B[idx, j] <= k]; right = idx[B[idx, j] > k]
        node.left = self._build(B, g, h, left, depth + 1)
        node.right = self._build(B, g, h, right, depth + 1)
        return node

    def _apply(self, node, B, idx, out):
        if node.feat < 0:
            out[idx] += node.value
            return
        left = idx[B[idx, node.feat] <= node.thr]
        right = idx[B[idx, node.feat] > node.thr]
        if len(left): self._apply(node.left, B, left, out)
        if len(right): self._apply(node.right, B, right, out)

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        B = self._bin(X, fit=True)
        y = y.astype(float)
        self.init_ = np.log((y.mean() + 1e-9) / (1 - y.mean() + 1e-9))
        F = np.full(len(y), self.init_)
        self.trees = []
        for _ in range(self.n_trees):
            p = sigmoid(F)
            g, h = p - y, np.maximum(p * (1 - p), 1e-6)
            idx = rng.choice(len(y), int(self.subsample * len(y)), replace=False)
            tree = self._build(B, g, h, idx, 0)
            upd = np.zeros(len(y))
            self._apply(tree, B, np.arange(len(y)), upd)
            F += self.lr * upd
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        B = self._bin(X)
        F = np.full(len(X), self.init_)
        for tree in self.trees:
            upd = np.zeros(len(X))
            self._apply(tree, B, np.arange(len(X)), upd)
            F += self.lr * upd
        return sigmoid(F)
