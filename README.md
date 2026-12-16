<div align="center">

<img src="figures/hero.svg" width="100%" alt="Maneuver Externality ML — a maneuvering satellite leaves its screened path and creates third-party risk during the ephemeris-staleness window τ" />

# Maneuver Externality ML

### Should a satellite maneuver to avoid a collision —<br/>if the maneuver itself creates risk for everyone else?

**A machine-learning decision policy that judges a collision-avoidance maneuver by its
net benefit to the whole orbital system — not by one pairwise probability.**
Every model is implemented **from scratch in NumPy**. No sklearn. No PyTorch. No black boxes.

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](#-quickstart)
[![NumPy only](https://img.shields.io/badge/models-from%20scratch%20in%20NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](#-whats-inside)
[![Tests](https://img.shields.io/badge/tests-11%2F11-brightgreen?style=flat-square)](#-quickstart)
[![Seeds](https://img.shields.io/badge/evaluation-3%20seeds%20%C2%B7%2030k%20alerts%2Fregime-0a84ff?style=flat-square)](#-headline-results)
[![Simulation](https://img.shields.io/badge/data-simulation%20only-f5c451?style=flat-square)](#-honest-limits)
[![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)](LICENSE)

[**📄 Paper**](paper/paper.md) · [**📊 Results**](RESULTS.md) · [**🧾 Model card**](MODEL_CARD.md) · [**▶ Quickstart**](#-quickstart) · [**⚠ Honest limits**](#-honest-limits) · [**🇮🇶 ملخص عربي**](#-ملخص-عربي)

</div>

---

> [!IMPORTANT]
> **Headline result — measured, 3 seeds, 30,000 alerts per regime.**
> In the hardest regime (shell density **and** ephemeris staleness beyond anything seen in training),
> the calibrated MLP + conformal-risk-control veto cuts **system risk by 78%** versus the fixed
> operator threshold `Pc > 1e-6` (2.470 ± 0.116 vs 11.308) and by **23%** versus the analytic
> externality rule (3.198) — closing most of the gap to an oracle that knows the latent truth (2.032).
> It is the only learned policy that clearly beats *never maneuvering at all* in that regime.

| | Fixed threshold `Pc > 1e-6` | Analytic rule | **This project** | Oracle (latent truth) |
|---|---:|---:|---:|---:|
| System risk, hardest OOD regime ↓ | 11.308 | 3.198 | **2.470 ± 0.116** | 2.032 |
| Harmful maneuvers, in-distribution ↓ | 22.1% | 7.6% | **5.4%** | — |

---

## 🛰 The problem nobody prices in

Classical conjunction assessment asks a **pairwise** question:

> Is the collision probability `Pc` above a threshold — say `1e-6`? Then maneuver.

That question is rational for one satellite. It is not obviously rational for the shell.
A maneuver moves the satellite onto a **new trajectory that has not been screened yet**,
while every other operator keeps screening against the **old** one. During that
ephemeris-staleness window `τ` — hours to days, depending on who shares data and how fast —
the maneuvering satellite flies partially blind, and can drift into a conjunction with a
third party that was never part of the original alert.

**A maneuver can be pairwise-rational and system-harmful.** In a sparse shell the
externality is negligible. In today's crowded shell — and far more in tomorrow's —
it is the decision.

This project learns the system question instead:

```text
net system benefit  =  Pc · effectiveness  −  third-party externality  −  fuel cost
                            ▲                        ▲
                     risk removed            risk created during τ,
                                             ∝ density N × staleness τ
```

Maneuver only when the net is positive. Veto when it is not — even if `Pc` looks scary.

```mermaid
flowchart LR
    A["🚨 Conjunction alert<br/>Pc · miss distance · geometry"] --> B["🌐 System context<br/>shell density N · staleness τ"]
    B --> C["🧠 MLP from scratch<br/>predicts net system benefit"]
    C --> D["🎚 Platt / temperature<br/>calibration"]
    D --> E{"🛑 CRC veto<br/>harmful-rate ≤ 5% target"}
    E -->|"net benefit is real"| F["✅ Maneuver"]
    E -->|"externality eats the gain"| G["✋ Veto — hold course"]
    style F fill:#14532d,color:#fff
    style G fill:#7f1d1d,color:#fff
    style E fill:#713f12,color:#fff
```

---

## 📊 Headline results

System risk = sum of Pc-equivalents over 30,000 alerts. **Lower is better.**
Mean ± sd over 3 seeds. Full tables, regret, calibration and sensitivity in [**RESULTS.md**](RESULTS.md).

| Policy | IID | OOD density | OOD τ | OOD both |
|---|---:|---:|---:|---:|
| Fixed `Pc > 1e-6` (operator-style) | 0.878 | 1.329 | 2.530 | 11.308 |
| Fixed `Pc > 1e-4` | 1.023 | 1.179 | 1.572 | 4.524 |
| Analytic externality rule (point Pc) | 0.829 | 1.041 | 1.520 | 3.198 |
| Joint: Possibility > ext (Jah upper end) | 0.830 | 1.062 | 1.569 | 3.957 |
| Joint: Necessity > ext (Jah lower end) | 0.849 | 1.067 | 1.601 | 2.747 |
| Logistic regression | 0.819 | 1.016 | 1.460 | 3.366 |
| MLP classifier | 0.820 | 1.002 | 1.421 | 2.622 |
| **MLP calibrated + CRC veto** | 0.822 | 1.006 | **1.420** | **2.470 ± 0.116** |
| GBM, externality features removed (ablation) | 0.840 | 1.168 | 2.014 | 8.312 |
| Never maneuver | 2.589 | 2.586 | 2.607 | 2.622 |
| Oracle (knows latent truth) | 0.806 | 0.953 | 1.297 | 2.032 |

<div align="center">
<img src="figures/system_risk_by_policy.svg" width="92%" alt="System risk by policy across IID and out-of-distribution regimes" />
<br/><sub><b>System risk by policy.</b> The fixed operator threshold collapses when density and staleness shift together; the externality-aware policy does not.</sub>
</div>

**The ablation is the proof.** Remove just two features — shell density `N` and staleness `τ` —
and out-of-distribution system risk jumps from 2.470 to **8.312**. The externality is not
decoration on the model. It *is* the signal, exactly where the danger is largest.

---

## 🔬 What the experiments actually found

Including the negative results — they are reported, not hidden.

1. **Conformal prediction sets do not give you a veto here.** With a confident classifier
   (AUC 0.9855 IID), the marginal conformal quantile is `q < 0.5`, which makes the abstain
   set `{0,1}` *structurally impossible* — measured abstention rate **0.000 in every regime**,
   marginal and Mondrian. Coverage is fine (~0.89–0.90 at α = 0.10); abstention is not.
2. **Conformal risk control does.** Choosing the maneuver threshold on a held-out calibration
   split to bound the harmful-maneuver rate at 5% (with the CRC finite-sample correction)
   yields thresholds `t ≈ 0.60–0.65`, a real veto band covering ~2.4% of alerts, a 5.4%
   harmful rate in-distribution — and the best OOD system risk measured.
   ⚠ The 5% bound **does not transfer** out of distribution (36.7% harmful in OOD-both).
   The guarantee is exchangeability-bound, and this repo says so wherever the number appears.
3. **Calibration helps in-distribution, not under shift.** ECE improves IID
   (MLP 0.0076 → 0.0053) but GBM's OOD ECE stays ≈ 0.18. Calibration is not a substitute
   for OOD robustness.
4. **GBM wins in-distribution and collapses out of it** (regret vs oracle 0.013 → 2.53);
   the MLP generalizes (0.014 → 0.59, and 0.437 with the CRC veto). Tree extrapolation
   beyond the training density/τ range is the failure mode.
5. **The joint Jah interval test: upper end harms, lower end earns clearance.**
   Comparing the externality against the *Possibility* (upper) end of Jah's
   [Necessity, Possibility] interval instead of point Pc makes OOD-both risk
   **worse** (3.957 vs 3.198, +24%) — it licenses marginal maneuvers exactly
   where the externality is largest. Comparing against *Necessity* (lower end:
   maneuver only if even the evidence floor exceeds the externality) cuts
   OOD-both risk to **2.747** (−14% vs point Pc) at a small IID cost
   (0.849 vs 0.829). Gating the MLP+CRC veto with either end does not beat the
   veto alone beyond noise (2.463 / 2.485 vs 2.470), though the Necessity gate
   cuts the OOD harmful rate 36.7% → 29.1%.
6. **Magnitude regression ≈ sign classification in-distribution, worse under shift.**
   Predicting `asinh(net)` matches the classifier IID (risk 0.818) but degrades more OOD
   (3.03) — magnitude errors compound when the environment moves.

| | |
|---|---|
| ![Calibration and CRC](figures/calibration_and_crc.svg) | ![OOD slice regret](figures/ood_slice_regret.svg) |
| **Calibration & the CRC veto** — reliability before/after Platt/temperature scaling, and where the veto band sits. | **Where regret concentrates OOD** — sliced by density, `Pc`, and `τ`; the hard cases are genuinely hard, not noise. |

---

## 🧪 Protocol — no test leakage, ever

```text
train 60k ──► val 15k ──► calA ──► calB ──► test 30k × 7 regimes
              early       Platt /   scaler choice,
              stopping    temper.   conformal + CRC
                                    threshold
```

- **7 evaluation regimes:** in-distribution, OOD density, OOD staleness, OOD both,
  plus sensitivity regimes (externality ×0.5, ×2, higher latent noise).
- **3 seeds**, fixed and reproducible (`1000 + seed`). Runtime ≈ 4 minutes on one CPU core.
- Policies are judged by **system risk** and **regret vs an oracle** that knows the latent
  truth — never by accuracy alone. A model can be accurate and still make the shell worse.

---

## ▶ Quickstart

```bash
git clone https://github.com/dolanexeee/maneuver-externality-ml.git
cd maneuver-externality-ml

pip install -r requirements.txt    # numpy + matplotlib only — that's the whole stack
python3 tests/test_core.py         # 11 tests, no pytest required
python3 run_experiment.py --quick  # ~20 s smoke run, 1 seed
python3 run_experiment.py          # full 3-seed run, ~4 min, regenerates results + figures
```

Outputs land in `results/results.json` and `figures/` — the same numbers and plots
quoted above, regenerated from scratch on your machine.

---

## 🗂 What's inside

```text
maneuver-externality-ml/
├── figures/
│   ├── hero.svg                    # the banner above — hand-drawn SVG
│   ├── system_risk_by_policy.svg   # headline chart
│   ├── calibration_and_crc.svg     # reliability + veto band
│   └── ood_slice_regret.svg        # where OOD regret concentrates
├── src/
│   ├── data.py          # simulation generator with latent externality truth;
│   │                    # IID / OOD-density / OOD-τ / OOD-both + sensitivity knobs
│   ├── models.py        # logistic regression · MLP classifier · MLP net-benefit
│   │                    # regressor · histogram GBM — all from scratch, Adam,
│   │                    # early stopping
│   ├── calibration.py   # Platt + temperature scaling, from scratch
│   └── metrics.py       # AUC / log-loss / Brier / ECE · system-risk & regret ·
│                        # split + Mondrian conformal · CRC threshold · OOD slices
├── paper/
│   ├── paper.md         # short paper (5 pp.): externality model + ML policy
│   ├── build_pdf.py     # markdown -> PDF (pip install reportlab)
│   └── README.md        # paper summary + build instructions
├── tests/test_core.py   # 11 tests
├── run_experiment.py    # the full protocol, end to end
├── RESULTS.md           # every measured table
├── MODEL_CARD.md        # intended use, limits, honest failure modes
└── LICENSE              # MIT
```

---

## ⚠ Honest limits

Read this before quoting any number from this repo.

- **Simulation only.** The externality model is calibrated to published orders of magnitude
  (≈ 3×10⁻⁶–2×10⁻⁵ per maneuver in today's shell) but is **not fitted to real CDM**
  (conjunction data message) records. The results prove the method inside the model —
  not operational readiness. **Not for flight dynamics or safety-of-life decisions.**
- **The 5% harmful-rate bound is in-distribution only.** Under density + staleness shift it
  degrades to 36.7%. Do not quote the 5% figure for shifted environments.
- **Novelty is narrow and composite:** system-level net-benefit target + third-party
  staleness externality + policy-regret-vs-oracle + OOD density/τ evaluation + CRC veto,
  in one measured study. ML for conjunction assessment, RL debris avoidance, and maneuver
  decision support all exist as prior art. **No "first ever" claim is made** — a deeper
  literature/patent audit would be needed for one.
- **Related work:** Jah's possibilistic collision-risk assessment argues a low Pc is
  not by itself evidence of safety — clearance must be earned by the evidence
  ([*Collision Clearance Must Be Earned*](https://www.preprints.org/manuscript/202612.0590),
  Preprints.org 2026, not peer-reviewed). That critique asks whether pairwise Pc
  deserves trust; this project asks whether acting on it helps the shell or exports
  risk to a third party during τ. The two stack: earned clearance **and** positive
  net system benefit before maneuvering.
- **Single-alert decisions.** No multi-alert coupling, no maneuver execution error, no
  operator game theory. The veto is unilateral, not a coordination protocol. Fuel cost is
  a Pc-equivalent proxy, not a propellant/lifetime model.
- **Next scientific step:** real CDM data, to measure `τ`, `⟨r²⟩`, and `ΣPc` empirically
  and replace the assumed externality form with a fitted one.

Full detail in [**MODEL_CARD.md**](MODEL_CARD.md).

---

## 🇮🇶 ملخص عربي

<div dir="rtl">

نموذج تعلّم آلي يقرّر: **هل مناورة تجنّب الاصطدام تفيد نظام الأقمار كلّه، أم تضرّ طرفاً ثالثاً؟**

المشغّلون اليوم يقرّرون بعتبة ثابتة لاحتمال الاصطدام، لكن المناورة نفسها تنقل القمر إلى
مسار جديد غير مفحوص، بينما بقية المشغّلين ما زالوا يفحصون ضدّ المسار القديم. أثناء فترة
قدم بيانات المدار **τ** قد يخلق القمر خطراً جديداً عند غيره — مناورة صحيحة لصاحبها،
وضارّة للنظام كلّه.

هذا المشروع يدرّب نماذج مبنية **من الصفر بـ NumPy** على صافي منفعة المناورة على مستوى
النظام، مع معايرة احتمالات وفيتو بمخاطرة مضبوطة. في أصعب الظروف خارج التوزيع خفّض
النموذج خطر النظام بنسبة **78%** مقارنة بعتبة المشغّل الثابتة، وبنسبة **23%** مقارنة
بالقاعدة التحليلية. وحذف ميزتَي الكثافة وقدم البيانات ضاعف الخطر أكثر من ثلاث مرات —
الخارجية هي الإشارة الحاسمة، مو زخرفة.

بصدق: البيانات **محاكاة بالكامل**، وضمان الـ5% للمناورات الضارّة يصمد داخل التوزيع فقط
وينهار خارجه — وهذا مكتوب صراحة في كل مكان يظهر فيه الرقم. الخطوة العلمية التالية:
بيانات اصطدام حقيقية.

</div>

---

<div align="center">

**Maneuver Externality ML** — because in a crowded sky, *not* maneuvering can be the maneuver.

[Results](RESULTS.md) · [Model card](MODEL_CARD.md) · [License](LICENSE)

<sub>MIT licensed. Simulation research — not for operational conjunction assessment.</sub>

</div>
