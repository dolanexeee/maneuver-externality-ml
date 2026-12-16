# When Avoiding a Collision Creates One: The Maneuver Externality and a Net-Benefit Machine-Learning Policy for Conjunction Avoidance

**dolan** · December 2026 · Simulation research — not for operational conjunction assessment
Code and data: https://github.com/dolanexeee/maneuver-externality-ml

## Abstract

Collision-avoidance decisions are usually made pairwise: if the collision
probability $P_c$ for one conjunction exceeds a fixed threshold, maneuver.
That rule is rational for the pair and can be irrational for the shell. A
maneuver moves a satellite onto a trajectory that has not yet been screened,
while other operators continue to screen against the old one. During the
ephemeris-staleness window $\tau$, the maneuver therefore creates third-party
risk — a *maneuver externality* — that the pairwise rule does not price in.
Calibrating an analytic externality model to published orders of magnitude,
we find that at the real operator threshold $P_c \sim 10^{-6}$, the marginal
maneuver in today's crowded shell is net harmful by a factor $R \approx
3$--$18$ unless ephemeris is shared within roughly 30 minutes. The publishable
form of the result is an acceptance curve $\theta^*(N,\tau) = \mathrm{ext}(N,\tau)$:
do not maneuver when $P_{c0} < \mathrm{ext}$, where $N$ is shell density.
We then learn the system-level decision directly. A calibrated multilayer
perceptron (MLP), implemented from scratch in NumPy and combined with a
conformal-risk-control (CRC) veto, predicts the *net system benefit* of a
maneuver. In the hardest simulated regime — density and staleness both beyond
the training range — it reduces system risk to $2.470 \pm 0.116$, versus
$11.308$ for the fixed $P_c > 10^{-6}$ threshold ($-78\%$), $3.198$ for the
analytic externality rule ($-23\%$), and $2.032$ for an oracle that knows the
latent truth (30,000 alerts per regime, 3 seeds). The CRC harmful-maneuver
rate is 5.4% in-distribution but 36.7% out of distribution: the guarantee
does not transfer under shift, and we report that failure rather than hide it.
We also test the joint formulation suggested by Jah's possibilistic
interval: comparing the externality against the Possibility (upper) end
instead of point $P_c$ *worsens* OOD-both system risk (3.957 vs 3.198,
+24%), while the Necessity (lower) end --- maneuver only if even the
evidence floor exceeds the externality --- improves it to 2.747 ($-14\%$)
at a small in-distribution cost. All results are simulation only. The decisive next step is measuring $\tau$,
$\langle r^2\rangle$, and $\sum P_c$ from real conjunction data messages (CDMs).

**Keywords:** conjunction assessment; collision avoidance; externality;
ephemeris staleness; machine learning; conformal risk control; out-of-distribution

## 1. Introduction

A conjunction alert poses an apparently simple question: is $P_c$ high enough
to justify a maneuver? Operational practice answers with a threshold. The
threshold in common discussion is $10^{-4}$; the threshold at which at least
one large operator actually maneuvers is far lower, around $P_c \sim 10^{-6}$
(with values as low as $3\times10^{-7}$ reported). Lower thresholds mean more
maneuvers, and each maneuver has a side effect that the pairwise calculation
ignores.

The mechanism is a screening asymmetry, not a generic increase in traffic. In
a homogeneous shell, maneuvering merely exchanges one set of random encounters
for a statistically similar set; that exchange is not, by itself, a net
externality. The net harm comes from asymmetry: the baseline trajectory has
been screened and its high-risk conjunctions mitigated, whereas the
post-maneuver trajectory is unscreened — by the maneuvering operator and,
crucially, by third parties still screening against the pre-maneuver
ephemeris — for a staleness window $\tau$. Only the additional, unmitigated
risk inside that window counts as externality. In a sparse shell it is
negligible. In a crowded shell with slow data sharing, it can exceed the risk
the maneuver removes.

A complementary critique of the same threshold rule comes from the evidence
side. Jah argues that a low $P_c$ is not by itself evidence of safety: it can
be produced by a covariance that is too small, mis-centred, or so inflated
that the probability dilutes, so collision clearance must be *earned* by the
evidence rather than read off a threshold [6]. His possibilistic assessment
(ESPF within TEAG) reports a credal interval for the collision event and, in
simulation, cleared no true collision where the operational $P_c$ rule
cleared most of them. The two critiques stack rather than compete: Jah's
asks whether the pairwise $P_c$ deserves trust at all; ours asks, even when
it does, whether acting on it helps the shell or merely exports risk to a
third party during $\tau$. A decision rule that took both seriously would
require earned clearance *and* positive net system benefit before
maneuvering — and would treat abstention as a warranted outcome, not a
failure to decide.

This paper makes two linked contributions. First, an analytic model that
turns the externality into an acceptance test, $P_{c0} > \mathrm{ext}(N,\tau)$,
and quantifies when the marginal maneuver at today's operator threshold is
net harmful. Second, a machine-learning policy that learns the net-benefit
decision from noisy alert features, evaluated by system risk and regret
against an oracle — including under out-of-distribution (OOD) shifts in
density and staleness, where fixed thresholds fail most severely. Novelty is
narrow and composite (Section 6); we make no priority or "first" claim.

## 2. The externality model

### 2.1 Net benefit and the acceptance curve

For a single alert, define the net system benefit of maneuvering as

$$\mathrm{net} = P_c \cdot \mathrm{effectiveness} - \mathrm{ext}(N,\tau,\langle r^2\rangle) - \mathrm{fuel},$$

where effectiveness is the fraction of the pairwise risk the maneuver
removes, $\mathrm{ext}$ is the expected third-party collision probability
created during $\tau$, $\langle r^2\rangle$ summarizes the effective
cross-sections of objects in the shell, and fuel is a $P_c$-equivalent cost
proxy. The externality grows with density $N$ and staleness $\tau$. The
decision rule implied by the model is not a fixed $P_c$ threshold but an
acceptance curve:

$$\theta^*(N,\tau) = \mathrm{ext}(N,\tau), \qquad \text{maneuver only if } P_{c0} > \theta^*.$$

Equivalently, define $R = \mathrm{ext}/P_{c0}$ for the marginal maneuver at
the operator threshold. $R > 1$ means the maneuver creates more expected
risk than it removes. Because $\theta^*$ moves with $\tau$, *ephemeris-sharing
speed is a safety variable, not an administrative detail*: the same shell is
safe to maneuver in with minute-scale sharing and harmful with day-scale
sharing.

### 2.2 Calibration: what $\tau$ actually is

An early version of this analysis used $\tau = 2$ days as typical. Adversarial
recalibration rejected that: the population-weighted $\tau$ in the
450–500 km shell is roughly 0.05–0.3 days — near 0–1 hours inside a single
coordinated constellation, 1–16 hours across participating operators, and
1–2+ days only for non-participants. That correction withdraws the stronger
claim made at $\theta = 10^{-4}$. But it is more than offset by the operator
threshold correction: at $P_c \sim 10^{-6}$ rather than $10^{-4}$, the
externality per maneuver today is $\mathrm{ext} \approx 3\times10^{-6}$ to
$1.9\times10^{-5}$ (for $\tau = 0.05$–$0.3$ days, $N \approx 10{,}200$,
realistic $\langle r^2\rangle$), so the marginal maneuver is net harmful by
$R \approx 3$–$18$ unless $\tau$ falls below roughly 30 minutes. This is the
sharpest honest form of the claim: it does not require tomorrow's shell; it
follows from today's threshold and today's sharing speeds, for the marginal
(low-$P_c$) maneuver. High-$P_c$ maneuvers remain clearly beneficial — the
argument is about where the threshold sits, not against maneuvering.

Sensitivity analysis supports the framing. Under cross-operator staleness
($\tau \sim 2$ days), the median break-even density is $N^* \approx 7{,}400$
objects in a 50 km shell at $\theta = 10^{-4}$, with $P(R>1 \text{ today})
\approx 56\%$ (45% under a mixed-$\tau$ population); at $\theta = 10^{-6}$,
$N^*$ collapses by a factor of about 100. Model maneuver counts at today's
density ($\approx$368k/year) are of the same order as publicly reported
constellation maneuver rates ($\approx$300k in 2025 for the largest operator),
a useful calibration anchor, though absolute collision rates in the model are
overstated (Section 6).

## 3. Learning the net-benefit policy

The analytic rule assumes the externality form is known. Operationally, an
operator observes noisy features — $P_c$ to within roughly 0.15–0.55 dex,
$N$ to $\pm8\%$, $\tau$ to $\pm35\%$, geometry, covariance quality, sharing
fraction, candidate count and correlation, and similar — and must decide
under uncertainty, including in regimes denser or staler than any seen in
training. We therefore learn the decision.

**Data.** Synthetic alerts are generated with a known latent truth:
$\mathrm{net} = P_c\cdot\mathrm{effectiveness} - \mathrm{ext} - \mathrm{fuel}$,
with $\mathrm{ext} \propto N\,\tau_{\mathrm{eff}}\,\langle r^2\rangle \times$
screening gain $\times$ compounding $\times$ a lognormal latent factor,
calibrated to the per-maneuver externality range above
($\approx 3\times10^{-6}$–$2\times10^{-5}$ in today's shell). Features are
noisy observations of the latent quantities. No real CDM records are used.

**Models.** Logistic regression, an MLP classifier, an MLP net-benefit
regressor (predicting $\mathrm{asinh}(\mathrm{net})$), and a histogram
gradient-boosting machine (GBM) — all implemented from scratch in NumPy
(Adam, early stopping), with no scikit-learn or PyTorch. Probabilities are
calibrated by Platt or temperature scaling selected on a held-out split.

**Veto.** Split-conformal prediction sets were tried first and failed
structurally (Section 5). The working mechanism is conformal risk control:
choose the maneuver threshold on a held-out calibration split so that the
harmful-maneuver rate (chosen maneuvers whose true net benefit is $\le 0$)
is bounded at a 5% target, with the CRC finite-sample correction [1]. This
yields thresholds $t \approx 0.60$–$0.65$ and a veto band covering about
2.4% of alerts: alerts the classifier leans toward maneuvering on, but not
confidently enough to accept the harmful-rate budget.

**Protocol.** Train 60k, validation 15k (early stopping), two calibration
splits (scaling, then scaler/conformal/CRC selection), test 30k alerts in
each of seven regimes: in-distribution (IID), OOD density, OOD $\tau$, OOD
both, and sensitivity regimes (externality $\times0.5$, $\times2$, higher
latent noise). Three seeds. Policies are judged by *system risk* (sum of
$P_c$-equivalents over the regime; lower is better) and *regret* versus an
oracle that knows the latent truth — never by accuracy alone, since an
accurate model can still make the shell worse. Baselines: fixed thresholds
$P_c > 10^{-6}$ and $P_c > 10^{-4}$, the analytic externality rule, and
never maneuvering.

## 4. Results

| Policy | IID | OOD density | OOD $\tau$ | OOD both |
|---|---:|---:|---:|---:|
| Never maneuver | 2.589 | 2.586 | 2.607 | 2.622 |
| Fixed $P_c > 10^{-6}$ | 0.878 | 1.329 | 2.530 | 11.308 |
| Fixed $P_c > 10^{-4}$ | 1.023 | 1.179 | 1.572 | 4.524 |
| Analytic externality rule (point $P_c$) | 0.829 | 1.041 | 1.520 | 3.198 |
| Joint: Possibility $>$ ext (upper end) | 0.830 | 1.062 | 1.569 | 3.957 |
| Joint: Necessity $>$ ext (lower end) | 0.849 | 1.067 | 1.601 | 2.747 |
| Logistic regression | 0.819 | 1.016 | 1.460 | 3.366 |
| MLP classifier | 0.820 | 1.002 | 1.421 | 2.622 |
| **MLP calibrated + CRC veto** | 0.822 | 1.006 | **1.420** | **2.470 ± 0.116** |
| GBM, externality features removed | 0.840 | 1.168 | 2.014 | 8.312 |
| Oracle (latent truth) | 0.806 | 0.953 | 1.297 | 2.032 |

*Table 1. System risk by policy (sum of $P_c$-equivalents, 30,000 alerts per
regime, mean over 3 seeds; $\pm$ sd shown for the headline cell). Full tables
in `RESULTS.md` in the repository.*

Three findings stand out.

**Fixed thresholds collapse under joint shift; the net-benefit policy does
not.** In-distribution, every reasonable policy is close (0.82–0.88). When
density and staleness shift together beyond the training range, the operator
threshold's system risk rises to 11.308 — more than four times worse than
never maneuvering at all (2.622) — because it keeps maneuvering on
low-$P_c$ alerts whose externality now dwarfs the risk removed. Its
harmful-maneuver rate reaches 83.6%. The MLP + CRC veto holds system risk at
$2.470 \pm 0.116$: $-78\%$ versus the fixed threshold, $-23\%$ versus the
analytic rule (3.198), with regret versus the oracle of 0.437 versus 9.276
for the fixed threshold. It is the only learned policy that clearly beats
never maneuvering in that regime.

**The externality features are the signal.** Removing just two features —
shell density $N$ and staleness $\tau$ — from the GBM raises OOD-both system
risk from the 2.47 range to 8.312. A model that cannot see density or
staleness cannot learn when a maneuver is system-harmful, however accurate
it is pairwise. This ablation is the empirical counterpart of the analytic
claim: the externality is not decoration on the decision; in the regimes
where the danger is largest, it *is* the decision.

**The joint interval test: which end matters.** Following Jah's reply
that "Possibility and Necessity are the bounds of consistent probability,"
we re-ran the acceptance test with the externality compared against each
end of a credal interval $[\mathrm{Necessity}, \mathrm{Possibility}]$
(observed $\log_{10} P_c$ widened by one observation-noise sd per side,
$k=1$ fixed a priori; a simulation analogue of his ESPF interval, not his
filter). The upper-end test, $\mathrm{Possibility} > \mathrm{ext}$, harms:
it licenses marginal maneuvers exactly where the externality is largest,
raising OOD-both risk to 3.957 (+24% vs point $P_c$) and the harmful rate
to 54.9%; widening to $k=2$ worsens it further (4.958). The lower-end
test, $\mathrm{Necessity} > \mathrm{ext}$, is the earned-clearance form:
maneuver only if even the evidence floor exceeds the externality. It cuts
OOD-both risk to 2.747 ($-14\%$ vs point $P_c$, harmful rate 35.9%) at a
small IID cost (0.849 vs 0.829) from refused beneficial marginal
maneuvers. Gating the MLP+CRC veto with either end does not beat the veto
alone beyond noise OOD-both (Possibility gate $2.463 \pm 0.111$, Necessity
gate $2.485 \pm 0.082$, veto alone $2.470 \pm 0.116$), though the
Necessity gate cuts the OOD harmful rate from 36.7% to 29.1%. The interval
does not double-count ignorance; it relocates the decision to the correct
end of it.

**The veto helps most where the externality is strongest.** Under
externality $\times2$ sensitivity, the CRC veto is the best policy measured
(0.899 vs 0.902 MLP-calibrated, 0.920 analytic, 1.041 fixed); under
externality $\times0.5$ it costs about 0.9% versus the unvetoed MLP — the
expected safety/optimality trade, measured in both directions. Regret OOD
concentrates where the decision is genuinely hard: high-$P_c$ alerts
($P_c \in [10^{-4},10^{-3}]$) where maneuvering is usually right but the
externality is also largest, and the densest slices (harmful rate 29.8% →
42.4% across density bins).

![System risk by policy](../figures/system_risk_by_policy.png)

*Figure 1. System risk by policy across IID and OOD regimes. The fixed
operator threshold collapses when density and staleness shift together; the
externality-aware policy does not.*

## 5. Negative results

We report the failures with the same prominence as the successes, because
two of them change how such a system should be built.

**Conformal prediction sets do not give a veto here.** With a confident
classifier (AUC 0.9855 IID), the marginal conformal quantile satisfies
$q < 0.5$, which makes the abstain set $\{0,1\}$ structurally impossible:
measured abstention is 0.000 in every regime, marginal and Mondrian, despite
correct coverage ($\approx$0.89–0.90 at $\alpha = 0.10$). Coverage is not
abstention. Conformal *risk control* on the harmful-maneuver rate is the
mechanism that works, because it thresholds the decision-relevant loss
directly [1].

**The CRC guarantee does not transfer OOD.** The 5% harmful-rate target holds
approximately in-distribution (5.4%) and degrades to 7.5% (OOD density),
15.1% (OOD $\tau$), and 36.7% (OOD both). This is expected — the guarantee is
exchangeability-bound — but it must be stated wherever the 5% figure appears:
a veto calibrated on today's shell offers no 5% promise in tomorrow's.
System risk still improves OOD because the veto removes the worst marginal
maneuvers; the *rate* guarantee, however, is void under shift, and any
operational version would need recalibration or shift-aware bounds.

**Calibration and model class behave differently under shift.** Calibration
improves IID expected calibration error (MLP 0.0076 → 0.0053) but does not
rescue OOD calibration (GBM ECE $\approx$ 0.18 OOD-both). The GBM is best
in-distribution and collapses OOD (regret 0.013 → 2.53): tree extrapolation
beyond the training density/$\tau$ range is the failure mode. The MLP
generalizes (regret 0.014 → 0.59; 0.437 with the veto). Magnitude regression
matches classification IID (0.818) but degrades more under shift (3.03);
magnitude errors compound when the environment moves.

## 6. Limitations and novelty

**Simulation only.** The externality functional form is assumed and
calibrated to published orders of magnitude, not fitted to real CDM records.
Absolute collision rates are overstated (uniform 10 m objects, isotropic
velocities, no slot coordination); the defensible outputs are thresholds,
ratios, and policy comparisons. Results prove the method inside the model,
not operational readiness. Nothing here is suitable for flight dynamics or
safety-of-life decisions.

**Scope.** Single-alert decisions: no multi-alert coupling, no maneuver
execution error, no operator game theory. The veto is unilateral, not a
coordination protocol. A fuller protocol suggested by the analytic work —
pre-committed signed candidate registry, pre-burn ephemeris publication priced
on delay, acceptance test $P_{c0} > \mathrm{ext}_{\mathrm{upper}}$,
third-party veto against a specific candidate, CVaR candidate selection under
correlation, post-burn orbit-determination audit — is a design direction, not
something evaluated here. Its core value would be reducing $\tau$ by
pre-publication, not candidate selection alone. Fuel cost is a
$P_c$-equivalent proxy, not a propellant or lifetime model. Duty-cycle
saturation and correlated candidates weaken some analytic thresholds at very
high densities; those regimes need a richer model.

**Novelty is narrow and composite:** a system-level net-benefit target, a
third-party staleness externality, regret-versus-oracle evaluation, OOD
density/$\tau$ regimes, and a CRC veto, in one measured study. Adjacent prior
art exists — ML for conjunction risk classification, reinforcement-learning
debris avoidance, maneuver decision support, secondary-conjunction analyses,
and qualitative discussion of maneuver externalities. A literature and
patent-web audit found no prior definition of $R$ with a third-party
screening-staleness window, no $P_{c0} > E[\mathrm{ext}]$ acceptance test,
and no affected-third-party veto outside the pair; the closest patent found
covers pairwise notification only. That audit is not a legal
freedom-to-operate opinion, and **no "first" claim is made**: novelty survives
only under the conjunction of those elements, and a deeper audit would be
needed for any priority claim.

## 7. Conclusion

The pairwise question "is $P_c$ above threshold?" omits the risk the maneuver
itself creates for third parties during the ephemeris-staleness window. At
the real operator threshold $P_c \sim 10^{-6}$, that omission is already
material: the marginal maneuver is net harmful by $R \approx 3$–$18$ unless
ephemeris is shared within about 30 minutes. The remedy is an acceptance
curve $\theta^*(N,\tau) = \mathrm{ext}(N,\tau)$ — and, as the experiments
show, a learned net-benefit policy with a risk-controlled veto implements
that remedy far more robustly under density and staleness shift than any
fixed threshold, cutting simulated system risk by 78% in the hardest regime
while honestly failing to keep its harmful-rate guarantee under the same
shift. The simulation has reached its honest ceiling. The decisive next step
is empirical: measure $\tau$, $\langle r^2\rangle$, and $\sum P_c$ from real
CDM data (e.g., public Space-Track / LeoLabs sources) and replace the assumed
externality form with a fitted one. Until then, the claim to carry away is
the conditional one: *sharing speed is a safety variable, and in a crowded
shell, not maneuvering can be the maneuver.*

## References

[1] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster.
Conformal risk control. *International Conference on Learning
Representations*, 2024. arXiv:2208.02814.

[2] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger. On calibration of modern
neural networks. *International Conference on Machine Learning*, 2017.

[3] J. C. Platt. Probabilistic outputs for support vector machines and
comparisons to regularized likelihood methods. In *Advances in Large Margin
Classifiers*, MIT Press, 1999.

[4] D. J. Kessler and B. G. Cour-Palais. Collision frequency of artificial
satellites: the creation of a debris belt. *Journal of Geophysical Research*,
83(A6):2637–2646, 1978.

[5] S. Alfano. Relating position uncertainty to maximum conjunction
probability. *Journal of the Astronautical Sciences*, 53(2):193–205, 2005.

[6] M. K. Jah. Collision Clearance Must Be Earned: Evaluating the
Usefulness of a Possibilistic Anthropogenic SpaceObject Collision Risk
Assessment. *Preprints.org*, 2026.
https://www.preprints.org/manuscript/202612.0590 (not peer-reviewed).

[7] Maneuver Externality ML — code, results, and model card.
https://github.com/dolanexeee/maneuver-externality-ml (MIT). Reproduce with
`python3 run_experiment.py` (3 seeds, $\approx$4 min, one CPU core);
11 tests via `python3 tests/test_core.py`.

*Reproducibility note.* All numbers in this paper are taken from
`RESULTS.md` / `results/results.json` in the repository and from the analytic
research notes summarized in Section 2; seeds are fixed ($1000 + \mathrm{seed}$).
Figure 1 is generated by the experiment script.
