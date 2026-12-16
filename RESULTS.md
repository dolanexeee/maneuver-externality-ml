# Results — measured, 3 seeds (mean ± sd), 30,000 alerts per regime

Source: `results/results.json` from `python3 run_experiment.py`
(runtime 226.6 s, one CPU core). System risk = sum of Pc-equivalents;
regret = system risk − oracle risk. Harmful % = share of chosen maneuvers
whose true net benefit ≤ 0.

## System risk by policy

| Policy | IID | OOD density | OOD τ | OOD both |
|---|---|---|---|---|
| never | 2.589±0.045 | 2.586±0.007 | 2.607±0.029 | 2.622±0.039 |
| fixed Pc>1e-6 | 0.878±0.012 | 1.329±0.008 | 2.530±0.041 | 11.308±0.037 |
| fixed Pc>1e-4 | 1.023±0.010 | 1.179±0.014 | 1.572±0.023 | 4.524±0.091 |
| analytic ext rule | 0.829±0.014 | 1.041±0.011 | 1.520±0.029 | 3.198±0.063 |
| logistic | 0.819±0.014 | 1.016±0.009 | 1.460±0.021 | 3.366±0.057 |
| MLP | 0.820±0.015 | 1.002±0.008 | 1.421±0.014 | 2.622±0.101 |
| MLP calibrated | 0.820±0.014 | 1.001±0.008 | 1.421±0.014 | 2.606±0.111 |
| **MLP cal + CRC veto** | 0.822±0.014 | 1.006±0.007 | **1.420±0.014** | **2.470±0.116** |
| MLP net regressor | **0.818±0.014** | 1.004±0.011 | 1.449±0.013 | 3.027±0.155 |
| GBM | 0.819±0.014 | 1.030±0.013 | 1.542±0.022 | 4.559±0.174 |
| GBM calibrated | 0.819±0.014 | 1.030±0.013 | 1.542±0.022 | 4.559±0.175 |
| GBM no ext features | 0.840±0.014 | 1.168±0.012 | 2.014±0.025 | 8.312±0.144 |
| oracle | 0.806±0.013 | 0.953±0.005 | 1.297±0.012 | 2.032±0.021 |

## Regret vs oracle

| Policy | IID | OOD density | OOD τ | OOD both |
|---|---|---|---|---|
| fixed Pc>1e-6 | 0.072 | 0.375 | 1.233 | 9.276 |
| analytic ext | 0.023 | 0.088 | 0.223 | 1.165 |
| MLP | 0.014 | 0.049 | 0.124 | 0.590 |
| MLP cal + CRC veto | 0.016 | 0.053 | 0.122 | **0.437** |
| GBM | 0.013 | 0.077 | 0.244 | 2.526 |
| GBM no ext features | 0.034 | 0.214 | 0.716 | 6.280 |
| never | 1.783 | 1.633 | 1.310 | 0.589 |

## Harmful-maneuver rate

| Policy | IID | OOD density | OOD τ | OOD both |
|---|---|---|---|---|
| fixed Pc>1e-6 | 22.1% | 35.9% | 59.6% | 83.6% |
| analytic ext | 7.6% | 9.9% | 16.5% | 45.4% |
| MLP cal + CRC veto | **5.4%** | 7.5% | 15.1% | **36.7%** |

CRC target was 5% on the IID calibration split (thresholds 0.596–0.652
across seeds; veto band 2.2–2.5% of alerts). The bound holds approximately
IID and degrades OOD — reported, not hidden.

## Calibration (ECE, lower better)

| Model | IID | OOD density | OOD τ | OOD both |
|---|---|---|---|---|
| MLP raw | 0.0076 | 0.0116 | 0.0311 | 0.0622 |
| MLP calibrated | **0.0053** | **0.0096** | **0.0289** | **0.0606** |
| GBM raw | 0.0072 | 0.0499 | 0.0914 | 0.1771 |
| GBM calibrated | **0.0048** | 0.0502 | 0.0911 | 0.1765 |

Scaler (Platt vs temperature) selected per seed on calB log-loss; Platt won
4 of 6 model-seed pairs. AUC unchanged by calibration (monotone maps):
MLP 0.9855 IID → 0.9726 OOD-both; GBM 0.9853 → 0.9643.

## Conformal sets (α = 0.10, calibrated MLP)

Coverage 0.898 IID, 0.891 OOD-density, 0.891 OOD-τ, 0.891 OOD-both
(Mondrian/class-conditional; marginal similar). **Abstain rate 0.000 in
every regime** — with q < 0.5 the {0,1} set is structurally impossible for
a confident binary classifier. This negative result motivated the CRC veto.

## OOD error slices (CRC veto, OOD-both)

Regret concentrates where the decision is genuinely hard:

- By density: regret/1k alerts 0.0096 (N 15–22k) → 0.0180 (N 22–32k);
  harmful rate 29.8% → 42.4%.
- By Pc: regret/1k peaks at Pc ∈ [1e-4, 1e-3] (0.0644) — high-Pc alerts
  where maneuvering is usually right but the externality is also largest.
  At Pc ∈ [1e-6, 1e-5] the veto almost never fires (maneuver rate 0.24%)
  and beneficial rate is 0.04%: the operator threshold maneuvers ~18k times
  in this band's neighbourhood, 83.6% of them harmful OOD.
- By τ: single OOD bin (τ 1–3.5 d), harmful rate 36.4%.

## Sensitivity (IID ranges, truth rescaled)

| Regime | fixed 1e-6 | analytic | MLP cal | CRC veto | oracle |
|---|---|---|---|---|---|
| ext ×0.5 | 0.813 | 0.802 | 0.798 | 0.804 | 0.784 |
| ext ×2 | 1.041 | 0.920 | 0.902 | **0.899** | 0.871 |
| latent σ=0.9 | 0.937 | 0.865 | 0.854 | 0.855 | 0.828 |

The CRC veto's advantage grows with externality strength (×2: best policy)
and costs a little when the externality is weaker than calibrated (×0.5:
+0.9% vs MLP cal) — the expected safety/optimality trade, measured.
