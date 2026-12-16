# Maneuver Externality ML

**Should a satellite maneuver to avoid a collision — if the maneuver itself
creates risk for everyone else?**

Classical conjunction assessment asks a pairwise question: is the collision
probability `Pc` above a threshold (e.g. `1e-6`)? This project asks the
system question. A maneuver changes the satellite's trajectory during the
ephemeris-staleness window `τ`, when other operators are still screening
against the *old* trajectory (screening asymmetry). In a dense shell, a
maneuver can be pairwise-rational and system-harmful.

We train ML models — implemented **from scratch in NumPy** (no sklearn, no
PyTorch) — to predict the sign/magnitude of the *net system benefit*

```
net = Pc · effectiveness − third-party externality − fuel cost
```

and evaluate decision policies by **system risk** (sum of Pc-equivalents over
30,000 alerts) and **policy regret vs an oracle** that knows the latent truth,
in-distribution and under out-of-distribution (OOD) shifts in shell density
`N` and staleness `τ`.

> **ملخص عربي:** نموذج تعلم آلي يقرر هل مناورة تجنّب الاصطدام تفيد نظام
> الأقمار كله أم تضر طرفاً ثالثاً أثناء فترة قدم بيانات المدار. النموذج
> الأفضل (MLP معايَر + فيتو بمخاطرة مضبوطة) خفّض خطر النظام في الظروف
> الأصعب خارج التوزيع بنسبة 78% مقارنة بعتبة المشغل الثابتة Pc>1e-6،
> وبنسبة 23% مقارنة بالقاعدة التحليلية. البيانات محاكاة بالكامل؛ النتيجة
> تثبت قوة المنهج داخل النموذج، لا جاهزية تشغيلية. التفاصيل والحدود في
> MODEL_CARD.md.

## Headline results (3 seeds, mean ± sd, 30k alerts/regime)

System risk (lower is better). Full tables in [RESULTS.md](RESULTS.md).

| Policy | IID | OOD density | OOD τ | OOD both |
|---|---|---|---|---|
| Fixed `Pc > 1e-6` (operator-style) | 0.878 | 1.329 | 2.530 | 11.308 |
| Analytic externality rule | 0.829 | 1.041 | 1.520 | 3.198 |
| MLP classifier | 0.820 | 1.002 | 1.421 | 2.622 |
| **MLP calibrated + CRC veto** | 0.822 | 1.006 | 1.420 | **2.470 ± 0.116** |
| GBM (no externality features, ablation) | 0.840 | 1.168 | 2.014 | 8.312 |
| Never maneuver | 2.589 | 2.586 | 2.607 | 2.622 |
| Oracle (latent truth) | 0.806 | 0.953 | 1.297 | 2.032 |

In the hardest regime (density + staleness beyond training), the CRC-veto
policy cuts system risk **78% vs the fixed operator threshold** and **23% vs
the analytic rule**, and is the only learned policy that clearly beats
"never maneuver". Removing the externality features (`N`, `τ`) nearly
quadruples OOD regret — the externality is the signal, not decoration.

![System risk by policy](figures/system_risk_by_policy.svg)

## What's inside

- `src/data.py` — simulation generator with latent externality truth;
  IID / OOD-density / OOD-τ / OOD-both regimes + sensitivity knobs.
- `src/models.py` — logistic regression, MLP (classifier + net-benefit
  regressor), histogram GBM. All from scratch, Adam, early stopping.
- `src/calibration.py` — Platt and temperature scaling, from scratch.
- `src/metrics.py` — AUC/log-loss/Brier/ECE, policy system-risk & regret,
  split + Mondrian conformal, conformal-risk-control (CRC) threshold,
  sliced OOD error analysis.
- `run_experiment.py` — full protocol, writes `results/results.json` and
  `figures/*.svg` (and `.png`). `--quick` for a 1-seed smoke run.
- `tests/test_core.py` — 10 tests, no pytest required.
- `MODEL_CARD.md` — intended use, limits, and honest failure modes.
- `RESULTS.md` — full measured tables.

## Protocol (no test leakage)

train (60k) → val (15k, early stopping) → calA (Platt/temperature fit) →
calB (scaler selection, conformal, CRC threshold) → test (30k × 7 regimes).
3 seeds. Runtime ≈ 4 minutes on one CPU core.

## Key findings, including the negative ones

1. **Conformal prediction sets do not give you a veto here.** With a
   confident classifier, the marginal conformal quantile is `q < 0.5`, which
   makes the abstain set `{0,1}` structurally impossible (measured abstain
   rate: 0.000 in every regime, marginal and Mondrian). Coverage is fine
   (~0.89–0.90 at α=0.10); abstention is not.
2. **Conformal risk control does.** Choosing the maneuver threshold on the
   calibration split to bound the harmful-maneuver rate at 5% (CRC
   finite-sample correction) gives thresholds `t ≈ 0.60–0.65`, a real
   abstention/veto band (~2.4% of alerts), IID harmful rate 5.4%, and the
   best OOD system risk. The 5% bound does **not** transfer OOD (harmful
   rate 36.7% in OOD-both) — the guarantee is exchangeability-bound, and we
   report that rather than hiding it.
3. **Calibration helps IID, not OOD.** ECE improves IID (MLP 0.0076→0.0053,
   GBM 0.0072→0.0048) and log-loss improves in most regimes, but GBM OOD ECE
   stays ≈0.18. Calibration is not a substitute for OOD robustness.
4. **GBM wins IID, collapses OOD** (regret 0.013 → 2.53); the MLP generalizes
   (regret 0.014 → 0.59). Tree extrapolation beyond the training density/τ
   range is the failure mode.
5. **Magnitude regression ≈ sign classification IID, worse OOD.** Predicting
   `asinh(net)` matches the classifier IID (risk 0.818) but degrades more
   OOD (3.03) — magnitude errors compound under shift.

![Calibration and CRC](figures/calibration_and_crc.svg)
![OOD slice regret](figures/ood_slice_regret.svg)

## Quickstart

```bash
pip install -r requirements.txt   # numpy, matplotlib only
python3 tests/test_core.py        # 10 tests
python3 run_experiment.py --quick # ~20 s smoke run
python3 run_experiment.py         # full 3-seed run, ~4 min
```

## Honest scope

- **Simulation only.** The externality model is calibrated to published
  orders of magnitude (ext ≈ 3e-6–2e-5 per maneuver in today's shell) but is
  not fitted to real CDM (conjunction data message) records. Results prove
  the method inside the model, not operational readiness.
- **Novelty is narrow and composite**: system-level net-benefit target +
  third-party staleness externality + policy-regret-vs-oracle + OOD density/τ
  evaluation + CRC veto. ML for conjunction assessment, RL debris avoidance,
  and maneuver decision support all exist. No "first ever" claim is made;
  a deeper literature/patent audit would be needed for one.
- Next scientific step: real CDM data to measure `τ`, `⟨r²⟩`, and `ΣPc`
  empirically.

## License

MIT — see [LICENSE](LICENSE).
