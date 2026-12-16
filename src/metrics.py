"""Metrics: classification, calibration, policy/system risk, conformal."""
from __future__ import annotations
import numpy as np


def auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    sp = p[order]
    i = 0
    r = ranks[order]
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            r[i:j + 1] = r[i:j + 1].mean()
        i = j + 1
    ranks[order] = r
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1)
        if m.sum():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def policy_metrics(data: dict, maneuver: np.ndarray) -> dict:
    """System-risk accounting for a boolean maneuver decision per alert."""
    pc, ext, eff, fc, net = data["pc"], data["ext"], data["eff"], data["fuel_cost"], data["net"]
    risk = np.where(maneuver, pc * (1 - eff) + ext + fc, pc)
    oracle_risk = np.where(net > 0, pc * (1 - eff) + ext + fc, pc)
    return dict(
        system_risk=float(risk.sum()),
        oracle_risk=float(oracle_risk.sum()),
        regret=float(risk.sum() - oracle_risk.sum()),
        maneuvers=int(maneuver.sum()),
        harmful_maneuvers=int((maneuver & (net <= 0)).sum()),
        missed_beneficial=int((~maneuver & (net > 0)).sum()),
    )


class SplitConformal:
    """Split-conformal prediction sets for binary classification.

    Score s = 1 - p(true label). Sets: {1} / {0} / {0,1} (abstain) / {} .
    Coverage guarantee holds under exchangeability (iid split); OOD coverage
    is reported empirically, not guaranteed.
    """

    def __init__(self, alpha=0.10):
        self.alpha = alpha

    def calibrate(self, y_cal, p_cal):
        s = np.where(y_cal == 1, 1 - p_cal, p_cal)
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - self.alpha)))
        self.q = float(np.sort(s)[min(k, n) - 1])
        return self

    def sets(self, p):
        in1 = (1 - p) <= self.q
        in0 = p <= self.q
        return in0, in1

    def evaluate(self, y, p):
        in0, in1 = self.sets(p)
        covered = np.where(y == 1, in1, in0)
        singleton = in0 ^ in1
        return dict(
            coverage=float(covered.mean()),
            abstain_rate=float((in0 & in1).mean()),
            empty_rate=float((~in0 & ~in1).mean()),
            singleton_rate=float(singleton.mean()),
            singleton_accuracy=float((np.where(in1, 1, 0)[singleton] == y[singleton]).mean())
            if singleton.any() else float("nan"),
        )


class MondrianConformal:
    """Class-conditional (Mondrian) split conformal.

    Separate quantiles q0, q1 per class. Unlike marginal conformal with a
    confident classifier (q < 0.5 makes the abstain set {0,1} structurally
    impossible), abstention is possible whenever q0 + q1 >= 1.
    Coverage is per-class under exchangeability within each class.
    """

    def __init__(self, alpha=0.10):
        self.alpha = alpha

    def calibrate(self, y_cal, p_cal):
        y_cal = np.asarray(y_cal); p_cal = np.asarray(p_cal, float)
        self.q = {}
        for c in (0, 1):
            s = np.where(y_cal == 1, 1 - p_cal, p_cal)[y_cal == c]
            n = len(s)
            k = int(np.ceil((n + 1) * (1 - self.alpha)))
            self.q[c] = float(np.sort(s)[min(k, n) - 1])
        return self

    def sets(self, p):
        p = np.asarray(p, float)
        return p <= self.q[0], (1 - p) <= self.q[1]

    def evaluate(self, y, p):
        y = np.asarray(y)
        in0, in1 = self.sets(p)
        covered = np.where(y == 1, in1, in0)
        singleton = in0 ^ in1
        return dict(
            coverage=float(covered.mean()),
            coverage_class0=float(in0[y == 0].mean()) if (y == 0).any() else float("nan"),
            coverage_class1=float(in1[y == 1].mean()) if (y == 1).any() else float("nan"),
            abstain_rate=float((in0 & in1).mean()),
            empty_rate=float((~in0 & ~in1).mean()),
            singleton_rate=float(singleton.mean()),
            singleton_accuracy=float((np.where(in1, 1, 0)[singleton] == y[singleton]).mean())
            if singleton.any() else float("nan"),
            q0=self.q[0], q1=self.q[1],
        )


def crc_threshold(p_cal, y_cal, target_harmful_rate=0.05):
    """Conformal-risk-control style threshold for the maneuver decision.

    Choose the smallest threshold t (maneuver iff p >= t) whose empirical
    harmful-maneuver rate on the calibration split -- fraction of chosen
    maneuvers whose true net benefit <= 0 -- is <= target, with the CRC
    finite-sample correction (n/(n+1))*R + 1/(n+1) <= target.
    Alerts with 0.5 <= p < t lean "maneuver" but are vetoed: that band is
    the abstention zone. Uses labels only, not latent net magnitudes.
    Returns (t, cal_harmful_rate, cal_maneuver_rate).
    """
    p = np.asarray(p_cal, float); y = np.asarray(y_cal)
    order = np.argsort(-p)
    ps, ys = p[order], y[order]
    cum_harmful = np.cumsum(ys == 0)
    counts = np.arange(1, len(p) + 1)
    rate = cum_harmful / counts
    corrected = (counts / (counts + 1)) * rate + 1.0 / (counts + 1)
    ok = corrected <= target_harmful_rate
    if not ok.any():
        return 1.0 + 1e-9, 0.0, 0.0
    # Largest maneuver set (smallest t) still satisfying the bound; require
    # the bound to hold at that prefix (CRC monotonicity is approximate for
    # ratio losses, so we scan all prefixes and take the largest valid one).
    k = int(np.max(np.where(ok)[0])) + 1
    t = float(ps[k - 1])
    return t, float(rate[k - 1]), float(k / len(p))


def slice_metrics(data: dict, maneuver: np.ndarray, key: str,
                  edges: list[float]) -> dict:
    """Policy regret / harmful rate sliced by a latent variable's bins."""
    vals = data[key]
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (vals >= lo) & (vals < hi)
        if m.sum() < 50:
            continue
        sub = {k: (v[m] if isinstance(v, np.ndarray) else v)
               for k, v in data.items()}
        pm = policy_metrics(sub, maneuver[m])
        out[f"{lo:g}-{hi:g}"] = dict(
            n=int(m.sum()),
            regret_per_1k=float(pm["regret"] / m.sum() * 1000),
            harmful_rate=float(pm["harmful_maneuvers"] / max(pm["maneuvers"], 1)),
            maneuver_rate=float(pm["maneuvers"] / m.sum()),
            beneficial_rate=float((sub["net"] > 0).mean()),
        )
    return out
