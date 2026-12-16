import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import (generate, analytic_ext_estimate, possibilistic_interval,
                      FEATURES)
from src.models import LogisticRegressionGD, MLP, HistGBM
from src.metrics import auc, policy_metrics, SplitConformal


def test_generate_shapes_and_label_consistency():
    d = generate(2000, np.random.default_rng(0), "iid")
    assert d["X"].shape == (2000, len(FEATURES))
    assert np.array_equal(d["y"], (d["net"] > 0).astype(int))
    assert np.all(d["ext"] > 0) and np.all((d["eff"] > 0) & (d["eff"] <= 0.99))


def test_ood_regimes_shift_density_and_tau():
    iid = generate(5000, np.random.default_rng(1), "iid")
    ood = generate(5000, np.random.default_rng(1), "ood_both")
    assert ood["N"].min() >= 15_000 and ood["tau"].min() >= 1.0
    assert iid["N"].max() <= 15_000 and iid["tau"].max() <= 1.0


def test_analytic_estimate_monotone_in_N_tau():
    X = np.zeros((2, len(FEATURES)))
    X[:, 1] = [3.0, 4.0]; X[:, 2] = [-1.0, 0.0]
    est = analytic_ext_estimate(X)
    assert est[1] > est[0] > 0


def test_possibilistic_interval_bounds_point_pc():
    d = generate(4000, np.random.default_rng(11), "iid")
    nec, pos = possibilistic_interval(d["X"], k=1.0)
    pc_obs = 10.0 ** d["X"][:, 0]
    assert np.all(nec <= pc_obs) and np.all(pos >= pc_obs)
    assert np.all(pos <= 1.0) and np.all(nec > 0)
    # Wider interval where covariance quality is lower.
    width = np.log10(pos / nec)
    low_q = d["X"][:, 7] < 0.3
    high_q = d["X"][:, 7] > 0.8
    assert width[low_q].mean() > width[high_q].mean()


def test_models_learn_signal():
    rng = np.random.default_rng(2)
    tr, te = generate(8000, rng, "iid"), generate(4000, rng, "iid")
    for model in [LogisticRegressionGD(epochs=200),
                  MLP(hidden=(32, 16), epochs=25, seed=0),
                  HistGBM(n_trees=120, seed=0)]:
        if isinstance(model, MLP):
            model.fit(tr["X"], tr["y"], te["X"], te["y"])
        else:
            model.fit(tr["X"], tr["y"])
        p = model.predict_proba(te["X"])
        assert p.shape == (4000,) and np.all((p >= 0) & (p <= 1))
        assert auc(te["y"], p) > 0.75


def test_oracle_policy_has_zero_regret():
    d = generate(5000, np.random.default_rng(3), "iid")
    m = policy_metrics(d, d["net"] > 0)
    assert abs(m["regret"]) < 1e-12 and m["harmful_maneuvers"] == 0


def test_conformal_coverage_iid():
    rng = np.random.default_rng(4)
    cal, te = generate(6000, rng, "iid"), generate(6000, rng, "iid")
    model = HistGBM(n_trees=100, seed=0).fit(cal["X"], cal["y"])
    conf = SplitConformal(alpha=0.10).calibrate(cal["y"], model.predict_proba(cal["X"]))
    ev = conf.evaluate(te["y"], model.predict_proba(te["X"]))
    assert ev["coverage"] >= 0.85  # nominal 0.90, finite-sample slack
    assert 0.0 <= ev["abstain_rate"] <= 1.0




def test_calibration_improves_or_matches_logloss_iid():
    from src.calibration import PlattScaler
    from src.metrics import logloss
    rng = np.random.default_rng(5)
    tr, cal, te = (generate(8000, rng, "iid"), generate(6000, rng, "iid"),
                   generate(6000, rng, "iid"))
    m = HistGBM(n_trees=120, seed=0).fit(tr["X"], tr["y"])
    pl = PlattScaler().fit(m.predict_proba(cal["X"]), cal["y"])
    raw = logloss(te["y"], m.predict_proba(te["X"]))
    cal_ll = logloss(te["y"], pl.predict(m.predict_proba(te["X"])))
    assert cal_ll <= raw + 0.01


def test_crc_threshold_controls_harmful_rate_iid():
    from src.metrics import crc_threshold
    rng = np.random.default_rng(6)
    tr, cal, te = (generate(10000, rng, "iid"), generate(8000, rng, "iid"),
                   generate(8000, rng, "iid"))
    m = MLP(hidden=(32, 16), epochs=25, seed=0).fit(
        tr["X"], tr["y"], cal["X"], cal["y"])
    t, cal_harmful, _ = crc_threshold(m.predict_proba(cal["X"]), cal["y"], 0.05)
    assert 0.5 < t < 1.0 and cal_harmful <= 0.05
    dec = m.predict_proba(te["X"]) >= t
    harmful_rate = (dec & (te["net"] <= 0)).sum() / max(dec.sum(), 1)
    assert harmful_rate <= 0.09  # target 5% + finite-sample/model slack
    band = ((m.predict_proba(te["X"]) >= 0.5)
            & (m.predict_proba(te["X"]) < t)).mean()
    assert band > 0  # abstention zone is non-empty (the original bug)


def test_net_regressor_sign_signal():
    rng = np.random.default_rng(7)
    tr, te = generate(10000, rng, "iid"), generate(5000, rng, "iid")
    reg = MLP(hidden=(32, 16), epochs=25, seed=0, task="reg").fit(
        tr["X"], np.arcsinh(tr["net"] / 1e-6), te["X"],
        np.arcsinh(te["net"] / 1e-6))
    pred = np.sinh(reg.predict(te["X"])) * 1e-6
    assert auc(te["y"], pred) > 0.85


def test_reproducibility_same_seed():
    a = generate(1000, np.random.default_rng(42), "ood_both")
    b = generate(1000, np.random.default_rng(42), "ood_both")
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["net"], b["net"])


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("all tests passed")
