# Paper — When Avoiding a Collision Creates One

Short paper (5 pages) linking the analytic maneuver-externality research
with this repository's machine-learning net-benefit policy.

- **Source:** [`paper.md`](paper.md) — abstract, model, method, results,
  negative results, limitations, conclusion, references.
- **Build the PDF:**

  ```bash
  pip install reportlab
  python3 paper/build_pdf.py   # writes paper/paper.pdf
  ```

  The PDF is a binary file, so it is not committed through the text-only
  push path used for this repository; build it from source with the command
  above (deterministic layout, A4, 5 pages, figure from `../figures/`).

**Honest core, in one paragraph.** At the real operator threshold
$P_c \sim 10^{-6}$, the marginal maneuver in today's shell is net harmful by
$R \approx 3$–$18$ unless ephemeris is shared within ~30 minutes. The
calibrated MLP + conformal-risk-control veto cuts simulated OOD system risk
to $2.470 \pm 0.116$ vs $11.308$ fixed-threshold (−78%), $3.198$ analytic
(−23%), $2.032$ oracle. Harmful rate 5.4% IID vs 36.7% OOD — the guarantee
does not transfer. Simulation only; next step is real CDM data. Novelty is
narrow and composite; no "first" claim.
