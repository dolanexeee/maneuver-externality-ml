"""Simulation data generator: externality-aware conjunction decisions.

Each row is one conjunction alert. The operator observes noisy features.
The latent truth includes a third-party externality created during the
ephemeris-staleness window tau after a maneuver (screening asymmetry),
maneuver effectiveness, and a fuel/opportunity cost expressed in
collision-probability-equivalent units.

Label: 1 iff maneuvering reduces *system* risk (net benefit > 0).
This differs from the classical pairwise rule "maneuver iff Pc > theta":
a maneuver can be pairwise-rational and system-harmful.
"""
from __future__ import annotations
import numpy as np

FEATURES = [
    "log10_pc_obs", "log10_N_obs", "log10_tau_obs", "sharing_frac",
    "log10_r2_obs", "rel_vel_kms", "tca_hours", "cov_quality",
    "fuel_frac", "candidates_K", "candidate_corr", "miss_km",
    "object_radius_m", "screening_age_h", "operator_mix",
]

# ext = C_EXT * N * tau * (r2 / R2_REF) * nonlinear interactions * latent
# Calibrated so ext ~ 3e-6..2e-5 at N~10,200, tau=0.05..0.3 d (today's shell),
# matching the maneuver-externality study this project extends.
C_EXT = 6.0e-9
R2_REF = 1.0e-4  # km^2, (10 m)^2


def generate(n: int, rng: np.random.Generator, regime: str = "iid",
             c_ext_scale: float = 1.0, latent_sigma: float = 0.45) -> dict:
    """Generate n alerts. Regimes: iid | ood_density | ood_tau | ood_both."""
    if regime == "iid":
        N = rng.uniform(2_000, 15_000, n)
        tau = np.exp(rng.uniform(np.log(0.01), np.log(1.0), n))  # days
    elif regime == "ood_density":
        N = rng.uniform(15_000, 32_000, n)
        tau = np.exp(rng.uniform(np.log(0.01), np.log(1.0), n))
    elif regime == "ood_tau":
        N = rng.uniform(2_000, 15_000, n)
        tau = np.exp(rng.uniform(np.log(1.0), np.log(3.5), n))
    elif regime == "ood_both":
        N = rng.uniform(15_000, 32_000, n)
        tau = np.exp(rng.uniform(np.log(1.0), np.log(3.5), n))
    else:
        raise ValueError(regime)

    # True collision probability of the alert (log-uniform, alert-like).
    log10_pc = rng.uniform(-8.0, -3.0, n)
    pc = 10.0 ** log10_pc

    r2 = np.exp(rng.normal(np.log(R2_REF), 0.7, n))          # <r^2> km^2
    rel_vel = rng.uniform(5.0, 15.0, n)                       # km/s
    tca_h = rng.uniform(2.0, 72.0, n)                         # hours to TCA
    cov_q = rng.uniform(0.1, 1.0, n)                          # covariance quality
    fuel = rng.uniform(0.05, 1.0, n)
    K = rng.integers(1, 17, n).astype(float)                  # candidate maneuvers
    corr = rng.uniform(0.0, 0.95, n)                          # candidate correlation
    miss_km = rng.uniform(0.05, 2.0, n)
    radius_m = rng.uniform(1.0, 30.0, n)
    screen_age_h = rng.uniform(0.0, 24.0, n)
    sharing = rng.uniform(0.0, 1.0, n)                        # ephemeris-sharing fraction
    op_mix = rng.uniform(0.0, 1.0, n)                         # cross-operator fraction

    # --- Latent truth -------------------------------------------------------
    # Effective staleness: sharing shrinks tau; cross-operator alerts stale more.
    tau_eff = tau * (1.0 - 0.75 * sharing) * (1.0 + 0.8 * op_mix)
    # Screened candidate choice: best-of-K with correlation -> diminishing returns.
    k_eff = 1.0 + (K - 1.0) * (1.0 - corr)
    screen_gain = 1.0 / (1.0 + 0.55 * np.log(k_eff))
    # Nonlinear interaction the analytic baseline does not know:
    # dense + stale shells compound super-linearly.
    compound = 1.0 + 0.9 * np.clip(N / 15_000.0 - 0.5, 0, None) * np.clip(tau_eff, 0, 2)
    latent = np.exp(rng.normal(0.0, latent_sigma, n))                 # unobserved multiplier
    ext = (C_EXT * c_ext_scale * N * tau_eff * (r2 / R2_REF) * (rel_vel / 10.0)
           * screen_gain * compound * latent)

    # Maneuver effectiveness: late TCA and low fuel reduce removed risk.
    eff = np.clip(0.55 + 0.45 * (1 - np.exp(-tca_h / 18.0)), 0, 0.99)
    eff *= np.clip(0.6 + 0.4 * fuel, 0, 1)
    eff = np.clip(eff, 0.05, 0.99)
    # Fuel/opportunity cost in Pc-equivalent units (scarce fuel costs more).
    fuel_cost = 2.0e-7 * (1.5 - fuel) * rng.uniform(0.5, 1.5, n)

    net = pc * eff - ext - fuel_cost
    y = (net > 0).astype(int)

    # --- Noisy observations -------------------------------------------------
    pc_noise = rng.normal(0, 0.55 - 0.4 * cov_q, n)           # dex
    log10_pc_obs = log10_pc + pc_noise
    N_obs = N * np.exp(rng.normal(0, 0.08, n))
    tau_obs = tau * np.exp(rng.normal(0, 0.35, n))            # reported staleness
    r2_obs = r2 * np.exp(rng.normal(0, 0.3, n))

    X = np.column_stack([
        log10_pc_obs, np.log10(N_obs), np.log10(tau_obs), sharing,
        np.log10(r2_obs), rel_vel, tca_h, cov_q, fuel, K, corr,
        miss_km, radius_m, screen_age_h, op_mix,
    ]).astype(np.float64)

    return dict(X=X, y=y, pc=pc, ext=ext, eff=eff, fuel_cost=fuel_cost,
                net=net, N=N, tau=tau, regime=regime)


def possibilistic_interval(X: np.ndarray, k: float = 1.0):
    """Jah-style credal interval [Necessity, Possibility] for Pc.

    The observed log10 Pc is noisy with sd sigma = 0.55 - 0.4*cov_quality
    dex (the generator's observation model). The interval widens the point
    estimate by k*sigma dex on each side: Possibility is the upper end
    (collision not ruled out above it), Necessity the lower end (collision
    risk the evidence cannot go below). Possibility/Necessity bound any
    consistent probability, per Jah: "Possibility and Necessity are the
    bounds of consistent probability."

    This is a simulation analogue of Jah's ESPF interval, not his filter:
    width comes from the known observation-noise model, not from a
    possibilistic state estimate. k=1 is fixed a priori, not tuned on test.
    """
    log10_pc_obs = X[:, 0]
    cov_q = X[:, 7]
    sigma = 0.55 - 0.4 * cov_q
    necessity = 10.0 ** (log10_pc_obs - k * sigma)
    possibility = np.minimum(10.0 ** (log10_pc_obs + k * sigma), 1.0)
    return necessity, possibility


def analytic_ext_estimate(X: np.ndarray) -> np.ndarray:
    """Classical analytic externality estimate from reported N and tau only.

    Deliberately the simple linear identity ext = C * N * tau: it does not
    know sharing, candidate screening, compounding, or effectiveness.
    """
    N_obs = 10.0 ** X[:, 1]
    tau_obs = 10.0 ** X[:, 2]
    return C_EXT * N_obs * tau_obs
