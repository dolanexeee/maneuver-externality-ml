#!/usr/bin/env python3
"""Train/evaluate externality-aware maneuver policies. Writes results/ + figures/.

Policies on identical alerts: never / always / fixed Pc thresholds /
analytic externality rule / logistic / MLP / HistGBM (all from scratch) /
Platt-calibrated MLP+GBM / MLP net-benefit regressor / CRC veto
(conformal-risk-control threshold on calibrated MLP) / oracle.

Calibration protocol (no test leakage): train -> val (early stopping) ->
calA (Platt scaling) -> calB (conformal + CRC threshold) -> test regimes.
OOD regimes shift density N and/or staleness tau beyond the training range.
Sensitivity regimes rescale the true externality constant / latent noise.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np

from src.data import (generate, analytic_ext_estimate, possibilistic_interval,
                      FEATURES)
from src.models import LogisticRegressionGD, MLP, HistGBM
from src.calibration import PlattScaler, TemperatureScaler
from src.metrics import (auc, logloss, brier, ece, policy_metrics,
                         SplitConformal, MondrianConformal, crc_threshold,
                         slice_metrics)

ROOT = Path(__file__).parent
REGIMES = ["iid", "ood_density", "ood_tau", "ood_both"]
SENSITIVITY = {  # name -> generate() kwargs, iid ranges otherwise
    "sens_ext_x0.5": dict(c_ext_scale=0.5),
    "sens_ext_x2": dict(c_ext_scale=2.0),
    "sens_latent_sigma_0.9": dict(latent_sigma=0.9),
}


def run_seed(seed: int, n_train: int, n_test: int) -> dict:
    rng = np.random.default_rng(1000 + seed)
    n_val, n_cal = max(n_train // 4, 2000), max(n_train // 4, 2000)
    train = generate(n_train, rng, "iid")
    val = generate(n_val, rng, "iid")
    cal = generate(n_cal, rng, "iid")
    tests = {r: generate(n_test, rng, r) for r in REGIMES}
    for name, kw in SENSITIVITY.items():
        tests[name] = generate(n_test, rng, "iid", **kw)

    models = {
        "logistic": LogisticRegressionGD(seed=seed).fit(train["X"], train["y"]),
        "mlp": MLP(seed=seed).fit(train["X"], train["y"], val["X"], val["y"]),
        "gbm": HistGBM(seed=seed).fit(train["X"], train["y"]),
    }
    # Net-benefit regressor: target asinh(net / 1e-6) keeps sign + magnitude.
    reg = MLP(seed=seed, task="reg").fit(
        train["X"], np.arcsinh(train["net"] / 1e-6),
        val["X"], np.arcsinh(val["net"] / 1e-6))
    keep = [i for i, f in enumerate(FEATURES)
            if f not in ("log10_N_obs", "log10_tau_obs")]
    gbm_abl = HistGBM(seed=seed).fit(train["X"][:, keep], train["y"])

    # Calibration split halves: calA fits scalers, calB fits conformal/CRC.
    idx = rng.permutation(len(cal["y"]))
    ia, ib = idx[:len(idx) // 2], idx[len(idx) // 2:]
    scalers, cal_info = {}, {}
    for name in ("mlp", "gbm"):
        p_a = models[name].predict_proba(cal["X"][ia])
        platt = PlattScaler().fit(p_a, cal["y"][ia])
        temp = TemperatureScaler().fit(p_a, cal["y"][ia])
        # Pick scaler by log-loss on calB (selection split, not test).
        p_b_raw = models[name].predict_proba(cal["X"][ib])
        cand = {"platt": platt, "temperature": temp}
        losses = {k: logloss(cal["y"][ib], s.predict(p_b_raw))
                  for k, s in cand.items()}
        best = min(losses, key=losses.get)
        scalers[name] = cand[best]
        cal_info[name] = dict(chosen=best, calB_logloss=losses,
                              raw_ece_calB=ece(cal["y"][ib], p_b_raw),
                              cal_ece_calB=ece(cal["y"][ib],
                                               cand[best].predict(p_b_raw)))
    p_calB_mlp = scalers["mlp"].predict(models["mlp"].predict_proba(cal["X"][ib]))
    t_crc, crc_cal_harmful, crc_cal_rate = crc_threshold(
        p_calB_mlp, cal["y"][ib], target_harmful_rate=0.05)
    conf_marg = SplitConformal(0.10).calibrate(cal["y"][ib], p_calB_mlp)
    conf_mond = MondrianConformal(0.10).calibrate(cal["y"][ib], p_calB_mlp)

    out = {"seed": seed, "label_rate_train": float(train["y"].mean()),
           "calibration": cal_info,
           "crc": dict(threshold=t_crc, cal_harmful_rate=crc_cal_harmful,
                       cal_maneuver_rate=crc_cal_rate),
           "regimes": {}}
    for regime, test in tests.items():
        X, y = test["X"], test["y"]
        pc_obs = 10.0 ** X[:, 0]
        probs = {name: m.predict_proba(X) for name, m in models.items()}
        probs["mlp_cal"] = scalers["mlp"].predict(probs["mlp"])
        probs["gbm_cal"] = scalers["gbm"].predict(probs["gbm"])
        probs["gbm_no_ext_features"] = gbm_abl.predict_proba(X[:, keep])
        pred_net = np.sinh(reg.predict(X)) * 1e-6

        decisions = {
            "never": np.zeros(len(y), bool),
            "always": np.ones(len(y), bool),
            "fixed_1e-6": pc_obs > 1e-6,
            "fixed_1e-4": pc_obs > 1e-4,
            "analytic_ext": pc_obs > analytic_ext_estimate(X),
            # Joint Jah formulation: compare externality against the ends
            # of the possibilistic interval [Necessity, Possibility]
            # instead of point Pc. Upper end = maneuver if collision is
            # not ruled out above ext; lower end = maneuver only if even
            # Necessity exceeds ext (earned clearance). k=1 fixed a priori.
            "joint_possibility": possibilistic_interval(X, 1.0)[1]
                                 > analytic_ext_estimate(X),
            "joint_necessity": possibilistic_interval(X, 1.0)[0]
                               > analytic_ext_estimate(X),
            "joint_possibility_k2": possibilistic_interval(X, 2.0)[1]
                                    > analytic_ext_estimate(X),
            "oracle": test["net"] > 0,
            "mlp_reg": pred_net > 0,
            # CRC veto: maneuver only above the risk-controlled threshold;
            # 0.5 <= p < t is the abstention/veto band.
            "mlp_crc_veto": probs["mlp_cal"] >= t_crc,
        }
        for name, p in probs.items():
            decisions[name] = p > 0.5
        # Joint ML + interval: CRC veto AND interval acceptance test.
        decisions["mlp_crc_and_necessity"] = (
            decisions["mlp_crc_veto"] & decisions["joint_necessity"])
        decisions["mlp_crc_and_possibility"] = (
            decisions["mlp_crc_veto"] & decisions["joint_possibility"])

        reg_out = {"label_rate": float(y.mean()), "policies": {},
                   "models": {},
                   "conformal_marginal_mlp_cal": conf_marg.evaluate(y, probs["mlp_cal"]),
                   "conformal_mondrian_mlp_cal": conf_mond.evaluate(y, probs["mlp_cal"]),
                   "crc_veto_band_rate": float(((probs["mlp_cal"] >= 0.5)
                                                & (probs["mlp_cal"] < t_crc)).mean()),
                   "reg_sign_auc": auc(y, pred_net)}
        for name, dec in decisions.items():
            reg_out["policies"][name] = policy_metrics(test, dec)
        for name, p in probs.items():
            reg_out["models"][name] = dict(auc=auc(y, p), logloss=logloss(y, p),
                                           brier=brier(y, p), ece=ece(y, p))
        if regime in ("iid", "ood_both"):
            reg_out["slices_mlp_crc"] = {
                "by_N": slice_metrics(test, decisions["mlp_crc_veto"], "N",
                                      [0, 5000, 10000, 15000, 22000, 32001]),
                "by_tau_days": slice_metrics(test, decisions["mlp_crc_veto"],
                                             "tau", [0, 0.05, 0.2, 1.0, 3.51]),
                "by_pc": slice_metrics(test, decisions["mlp_crc_veto"], "pc",
                                       [0, 1e-7, 1e-6, 1e-5, 1e-4, 1.1e-3]),
            }
            reg_out["slices_fixed_1e-6"] = {
                "by_N": slice_metrics(test, decisions["fixed_1e-6"], "N",
                                      [0, 5000, 10000, 15000, 22000, 32001]),
                "by_tau_days": slice_metrics(test, decisions["fixed_1e-6"],
                                             "tau", [0, 0.05, 0.2, 1.0, 3.51]),
            }
        out["regimes"][regime] = reg_out
    return out


def aggregate(runs: list[dict]) -> dict:
    """Recursive mean/sd over seeds for every numeric leaf."""
    def agg(vals):
        if isinstance(vals[0], dict):
            keys = set.intersection(*[set(v) for v in vals])
            return {k: agg([v[k] for v in vals]) for k in sorted(keys)}
        if isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            return dict(mean=float(np.mean(vals)), sd=float(np.std(vals)))
        return vals[0]
    return agg([r["regimes"] for r in runs])


def figures(agg: dict, runs: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)

    order = ["never", "fixed_1e-6", "fixed_1e-4", "analytic_ext", "logistic",
             "mlp", "mlp_cal", "mlp_crc_veto", "mlp_reg", "gbm", "gbm_cal",
             "gbm_no_ext_features", "oracle"]
    labels = ["never", "Pc>1e-6", "Pc>1e-4", "analytic\next", "logistic",
              "MLP", "MLP\ncal", "MLP+CRC\nveto", "MLP net\nregressor",
              "GBM", "GBM\ncal", "GBM no ext\nfeatures", "oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, regime, title in [(axes[0], "iid", "IID test"),
                              (axes[1], "ood_both", "OOD: density + staleness")]:
        risks = [agg[regime]["policies"][p]["system_risk"]["mean"] for p in order]
        errs = [agg[regime]["policies"][p]["system_risk"]["sd"] for p in order]
        colors = ["#888"] * 4 + ["#2a7"] * 5 + ["#27a", "#27a", "#c44", "#222"]
        ax.bar(labels, risks, yerr=errs, capsize=3, color=colors)
        ax.set_title(f"System risk per test set — {title}")
        ax.set_ylabel("expected collisions (sum of Pc-equivalents)")
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "system_risk_by_policy.png", dpi=160)
    fig.savefig(ROOT / "figures" / "system_risk_by_policy.svg")
    plt.close(fig)

    # Calibration (ECE) raw vs calibrated, and CRC/conformal summary.
    regimes = REGIMES
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(regimes)); w = 0.18
    for i, (name, lab) in enumerate([("mlp", "MLP raw"), ("mlp_cal", "MLP cal"),
                                     ("gbm", "GBM raw"), ("gbm_cal", "GBM cal")]):
        axes[0].bar(x + (i - 1.5) * w,
                    [agg[r]["models"][name]["ece"]["mean"] for r in regimes],
                    width=w, label=lab)
    axes[0].set_xticks(x, regimes, rotation=20)
    axes[0].set_ylabel("ECE (lower is better)"); axes[0].legend(fontsize=8)
    axes[0].set_title("Calibration error by regime")
    harm = []
    for r in regimes:
        pol = agg[r]["policies"]["mlp_crc_veto"]
        harm.append(pol["harmful_maneuvers"]["mean"]
                    / max(pol["maneuvers"]["mean"], 1))
    axes[1].bar(x, harm, color="#27a", label="CRC veto harmful rate")
    axes[1].axhline(0.05, color="#c44", ls="--", label="CRC target 5% (iid cal)")
    axes[1].bar(x, [agg[r]["crc_veto_band_rate"]["mean"] for r in regimes],
                color="#2a7", alpha=0.55, label="veto-band (abstain) rate")
    axes[1].set_xticks(x, regimes, rotation=20); axes[1].legend(fontsize=8)
    axes[1].set_title("CRC veto: harmful rate + abstention band")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "calibration_and_crc.png", dpi=160)
    fig.savefig(ROOT / "figures" / "calibration_and_crc.svg")
    plt.close(fig)

    # OOD slice regret by density for CRC veto vs fixed threshold.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for src, lab, col in [("slices_mlp_crc", "MLP+CRC veto", "#27a"),
                          ("slices_fixed_1e-6", "fixed Pc>1e-6", "#c44")]:
        bins = agg["ood_both"][src]["by_N"]
        xs = list(bins.keys())
        ys = [bins[b]["regret_per_1k"]["mean"] for b in xs]
        es = [bins[b]["regret_per_1k"]["sd"] for b in xs]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=lab, color=col)
    ax.set_xlabel("shell density N (objects)"); ax.set_ylabel("regret per 1k alerts")
    ax.set_title("OOD regret by density slice"); ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "ood_slice_regret.png", dpi=160)
    fig.savefig(ROOT / "figures" / "ood_slice_regret.svg")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="1 seed, smaller n (smoke / reproducibility check)")
    args = ap.parse_args()
    seeds = [0] if args.quick else [0, 1, 2]
    n_train, n_test = (12_000, 6_000) if args.quick else (60_000, 30_000)
    t0 = time.time(); runs = []
    for s in seeds:
        print(f"seed {s} ...", flush=True)
        runs.append(run_seed(s, n_train, n_test))
    agg = aggregate(runs)
    (ROOT / "results").mkdir(exist_ok=True)
    payload = dict(config=dict(seeds=seeds, n_train=n_train, n_test=n_test,
                               features=FEATURES, quick=args.quick),
                   runtime_s=round(time.time() - t0, 1), aggregate=agg, runs=runs)
    out_name = "results_quick.json" if args.quick else "results.json"
    (ROOT / "results" / out_name).write_text(json.dumps(payload, indent=2))
    if not args.quick:
        figures(agg, runs)
    for regime in REGIMES + list(SENSITIVITY):
        print(f"\n== {regime} ==")
        for pol, m in agg[regime]["policies"].items():
            print(f"{pol:22s} risk={m['system_risk']['mean']:.5f}±{m['system_risk']['sd']:.5f} "
                  f"regret={m['regret']['mean']:.5f} man={m['maneuvers']['mean']:.0f} "
                  f"harmful={m['harmful_maneuvers']['mean']:.0f}")
        for mdl, m in agg[regime]["models"].items():
            print(f"{mdl:22s} AUC={m['auc']['mean']:.4f} logloss={m['logloss']['mean']:.4f} "
                  f"ECE={m['ece']['mean']:.4f}")
        c = agg[regime]["conformal_mondrian_mlp_cal"]
        print(f"mondrian: cov={c['coverage']['mean']:.3f} abstain={c['abstain_rate']['mean']:.3f} "
              f"empty={c['empty_rate']['mean']:.3f} | CRC band="
              f"{agg[regime]['crc_veto_band_rate']['mean']:.3f}")
    print("\nCRC thresholds:", [round(r["crc"]["threshold"], 4) for r in runs])
    print("calibration:", [r["calibration"] for r in runs])
    print(f"runtime {payload['runtime_s']}s")


if __name__ == "__main__":
    main()
