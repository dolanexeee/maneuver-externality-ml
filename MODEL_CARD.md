# Model Card — Maneuver Externality ML

## Intended use
Research/portfolio demonstration of externality-aware decision policies for
satellite conjunction avoidance, evaluated entirely in simulation. **Not**
for operational conjunction assessment, flight dynamics, or safety-of-life
decisions.

## Data
Synthetic alerts from `src/data.py`. Latent truth: net benefit =
Pc·effectiveness − third-party externality − fuel cost, with externality
∝ N·τ_eff·⟨r²⟩·screening-gain·compounding·lognormal latent, calibrated to
published orders of magnitude (≈3e-6–2e-5 per maneuver in today's shell).
Features are noisy observations (Pc ±~0.15–0.55 dex, N ±8%, τ ±35%, …).
No real CDM records were used.

## Models
Logistic regression, MLP classifier, MLP net-benefit regressor, histogram
GBM — all from scratch in NumPy. Platt/temperature calibration on a held-out
split; CRC (conformal risk control) maneuver threshold targeting ≤5%
harmful maneuvers on IID calibration data.

## Measured performance
See RESULTS.md. Headline: OOD (density+staleness beyond training) system
risk 2.470±0.116 for MLP-cal+CRC-veto vs 11.308 fixed-threshold, 3.198
analytic rule, 2.032 oracle (30k alerts, 3 seeds).

## Limitations & failure modes (measured)
- Simulation-only; externality functional form is assumed, not fitted.
  Sensitivity to ext×0.5/×2 and latent noise is reported in RESULTS.md.
- CRC harmful-rate bound is exchangeability-bound: 5.4% IID → 36.7%
  OOD-both. Do not quote the 5% figure for shifted environments.
- Conformal prediction sets never abstain here (q<0.5); coverage ≈0.89
  does not imply a usable veto.
- GBM extrapolates badly OOD (ECE 0.18, regret ×200 vs IID). Prefer MLP
  under shift; neither is validated on real data.
- Single-alert decisions: no multi-alert coupling, no maneuver execution
  error, no operator game theory. The veto is unilateral, not a protocol.
- Fuel cost is a Pc-equivalent proxy, not a real propellant/lifetime model.

## Novelty statement (honest)
Composite and narrow: system-level net-benefit target + third-party
staleness externality + regret-vs-oracle + OOD density/τ evaluation + CRC
veto, in one measured study. Adjacent prior art exists (CDM risk
classification, RL debris avoidance, maneuver decision support). No
priority/"first" claim is made.

## Reproducibility
Fixed seeds (1000+seed), `python3 run_experiment.py` regenerates
`results/results.json` and all figures in ~4 min on one CPU core.
`--quick` smoke run ~20 s. Tests: `python3 tests/test_core.py` (10 tests).
