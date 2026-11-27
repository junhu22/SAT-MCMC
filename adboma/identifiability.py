"""Closed-form Fisher identifiability geometry & empirical staleness diagnostics.

Implements:
  - Closed-form Fisher information matrix for f(a) = f0 * [1 - alpha * (a/a_ref)^gamma]
    establishing the intrinsic alpha-gamma degeneracy ridge (Sections 5.4 & 6).
  - Practical identifiability contraction ratio kappa_j <= 1/sqrt(10) (Section 3.3, Eq. 13).
  - Empirical staleness S_hat(s, t) (Definition 1, Eq. 11) and its subadditive
    linear growth bound (Theorem 2, Eq. 12).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class FisherIdentifiabilityReport:
    """Closed-form Fisher information diagnostics for (f0, alpha, gamma)."""

    fisher_matrix: np.ndarray
    covariance_matrix: np.ndarray
    correlation_matrix: np.ndarray
    alpha_gamma_corr: float
    alpha_gamma_corr_fixed_f0: float
    condition_number: float
    amplitude_decades: float
    std_errors: np.ndarray


def fisher_alpha_gamma_analysis(
    amplitudes: np.ndarray,
    f0: float,
    alpha: float,
    gamma: float,
    sigma_f: float,
    a_ref: float = 100e-6,
) -> FisherIdentifiabilityReport:
    """Compute exact Fisher information and marginal alpha-gamma correlation.

    Under per-window Gaussian frequency scatter ``sigma_f`` around
        f(a) = f0 * [1 - alpha * (a / a_ref)^gamma],
    the 3x3 Fisher matrix for theta = (f0, alpha, gamma) is J^T J / sigma_f^2.
    """
    a = np.asarray(amplitudes, dtype=float)
    u = np.clip(a / a_ref, 1e-12, None)
    ug = u**gamma
    log_u = np.log(u)

    # Jacobian columns: [df/df0, df/dalpha, df/dgamma]
    j_f0 = 1.0 - alpha * ug
    j_alpha = -f0 * ug
    j_gamma = -f0 * alpha * ug * log_u
    J = np.column_stack([j_f0, j_alpha, j_gamma])

    fisher = (J.T @ J) / (sigma_f**2)
    cov = np.linalg.inv(fisher)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)

    # Conditional (alpha, gamma) block with f0 held fixed
    cov_cond = np.linalg.inv(fisher[1:, 1:])
    sd_cond = np.sqrt(np.diag(cov_cond))
    corr_cond = float(cov_cond[0, 1] / (sd_cond[0] * sd_cond[1]))

    eigvals = np.linalg.eigvalsh(fisher)
    cond_num = float(eigvals[-1] / max(eigvals[0], 1e-30))
    decades = float(np.log10(np.max(a) / np.min(a)))

    return FisherIdentifiabilityReport(
        fisher_matrix=fisher,
        covariance_matrix=cov,
        correlation_matrix=corr,
        alpha_gamma_corr=float(corr[1, 2]),
        alpha_gamma_corr_fixed_f0=corr_cond,
        condition_number=cond_num,
        amplitude_decades=decades,
        std_errors=sd,
    )


def posterior_contraction_ratio(
    sigma_post: float, sigma_prior: float, threshold: float = 1.0 / np.sqrt(10.0)
) -> tuple[float, bool]:
    """Posterior contraction criterion kappa_j = sigma_post / sigma_prior (Eq. 13).

    Returns ``(kappa_j, passes_contraction_leg)`` where ``kappa_j <= 1/sqrt(10)``
    implies at least 90% of posterior precision comes from the data.
    """
    kappa = float(sigma_post / sigma_prior)
    return kappa, bool(kappa <= threshold)


def empirical_staleness(log_weights: np.ndarray) -> float:
    """Empirical staleness S_hat(s, t) = max_n log w_n - min_n log w_n (Def. 1)."""
    lw = np.asarray(log_weights, dtype=float)
    return float(np.max(lw) - np.min(lw))


def staleness_linear_bound(
    initial_staleness: float, log_weight_increments: Sequence[np.ndarray]
) -> float:
    """Subadditive linear upper bound on empirical staleness (Theorem 2, Eq. 12)."""
    bound = float(initial_staleness)
    for delta in log_weight_increments:
        arr = np.asarray(delta, dtype=float)
        bound += float(np.max(arr) - np.min(arr))
    return bound
