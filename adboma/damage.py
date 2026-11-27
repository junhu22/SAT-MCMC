"""Comparative synthetic damage-detection benchmark (Section 4.3 & Table 6).

Compares four strategies under a typhoon-like amplitude profile:
  - Method A : naive fixed-threshold deviation from pre-event mean
  - Method B : post-hoc power-law fitted to ALL windows (including damaged ones)
  - Method B': post-hoc power-law fitted to BASELINE windows only
  - Method C : AD-BOMA baseline-only power-law + monitoring base-frequency shift
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.optimize import curve_fit

from adboma.closely_spaced import power_law_freq


@dataclass
class DamageBenchmarkResult:
    """Summary metrics across Monte Carlo repetitions."""

    auc: Dict[str, float]
    tpr_at_5pct_fpr: Dict[str, float]
    f0_bias_pct: Dict[str, float]
    n_reps: int


def synthetic_typhoon_amplitudes(n_windows: int = 141, peak_idx: int = 52) -> np.ndarray:
    """Generate a synthetic 2.18-decade typhoon-like RMS amplitude trajectory (in g).

    Spans 4.2 ug to 633 ug without using any confidential field recordings.
    """
    t = np.arange(n_windows, dtype=float)
    base_ug = 12.0
    storm_ug = 621.0 * np.exp(-0.5 * ((t - peak_idx) / 9.5) ** 2)
    tail_ug = 18.0 * np.exp(-0.5 * ((t - (peak_idx + 22)) / 18.0) ** 2)
    a_ug = np.clip(base_ug + storm_ug + tail_ug, 4.2, 633.0)
    a_ug[0] = 4.2
    a_ug[peak_idx] = 633.0
    return a_ug * 1e-6


def _roc_metrics(scores_null: np.ndarray, scores_dmg: np.ndarray, fpr_target: float = 0.05):
    thresh = np.quantile(scores_null, 1.0 - fpr_target)
    tpr_at_target = float(np.mean(scores_dmg > thresh))
    all_t = np.sort(np.unique(np.concatenate([scores_null, scores_dmg])))
    fprs = np.array([np.mean(scores_null > t) for t in all_t])
    tprs = np.array([np.mean(scores_dmg > t) for t in all_t])
    order = np.argsort(fprs)
    auc = float(np.trapezoid(tprs[order], fprs[order]))
    return auc, tpr_at_target


def _fit_power_law(a: np.ndarray, f: np.ndarray, a_ref: float = 100e-6):
    f0_init = float(np.max(f))
    popt, _ = curve_fit(
        lambda x, f0, alpha, gamma: power_law_freq(x, f0, alpha, gamma, a_ref),
        a,
        f,
        p0=[f0_init, 0.02, 0.4],
        bounds=([f0_init * 0.8, 1e-4, 0.05], [f0_init * 1.2, 0.25, 2.5]),
        maxfev=10000,
    )
    return popt


def run_damage_detection_benchmark(
    n_reps: int = 100,
    damage_shift: float = -0.02,
    damage_start: int = 70,
    noise_hz: float = 4e-4,
    seed: int = 2026,
) -> DamageBenchmarkResult:
    """Run synthetic Monte Carlo comparison of Methods A, B, B', and C."""
    rng = np.random.default_rng(seed)
    a = synthetic_typhoon_amplitudes()
    n_win = len(a)
    f0_true, alpha_true, gamma_true, a_ref = 0.247, 0.020, 0.40, 100e-6

    f_clean = power_law_freq(a, f0_true, alpha_true, gamma_true, a_ref)
    mon = np.arange(n_win) >= damage_start
    base = ~mon

    scores_null = {m: np.zeros(n_reps) for m in ("A", "B", "B_prime", "C")}
    scores_dmg = {m: np.zeros(n_reps) for m in ("A", "B", "B_prime", "C")}
    f0_est_dmg = {"B": [], "B_prime": [], "C": []}

    # Pre-storm calm reference (windows 0..30) for Method A, matching Section 4.3
    calm_ref = np.arange(n_win) < 30

    for r in range(n_reps):
        for is_dmg in (False, True):
            f_true = f_clean.copy()
            if is_dmg:
                f_true[mon] = power_law_freq(
                    a[mon], f0_true * (1.0 + damage_shift), alpha_true, gamma_true, a_ref
                )
            f_obs = f_true + rng.normal(0.0, noise_hz, size=n_win)
            bucket = scores_dmg if is_dmg else scores_null

            # Method A: naive threshold (max absolute deviation from calm pre-storm mean)
            f_ref_a = float(np.mean(f_obs[calm_ref]))
            bucket["A"][r] = float(np.max(np.abs(f_obs - f_ref_a)))

            # Method B: power-law fitted to ALL windows (damage corrupts the fit -> bias)
            p_all = _fit_power_law(a, f_obs, a_ref)
            res_all = f_obs - power_law_freq(a, *p_all, a_ref)
            bucket["B"][r] = float(np.max(np.abs(res_all)))
            if is_dmg:
                ratio_mon = (a[mon] / a_ref) ** p_all[2]
                f0_mon_b = float(np.mean(f_obs[mon] / (1.0 - p_all[1] * ratio_mon)))
                f0_est_dmg["B"].append((f0_mon_b - p_all[0]) / p_all[0] * 100.0)

            # Method B' & C: power-law fitted to BASELINE windows only
            p_base = _fit_power_law(a[base], f_obs[base], a_ref)
            f_expected_mon = power_law_freq(a[mon], *p_base, a_ref)
            bucket["B_prime"][r] = float(np.abs(np.mean(f_obs[mon] - f_expected_mon)))

            # Method C: re-estimate base frequency f0 on monitoring windows
            factor_mon = 1.0 - p_base[1] * (a[mon] / a_ref) ** p_base[2]
            f0_post = float(np.sum(f_obs[mon] * factor_mon) / np.sum(factor_mon**2))
            bucket["C"][r] = float(abs(f0_post - p_base[0]))
            if is_dmg:
                pct = (f0_post - p_base[0]) / p_base[0] * 100.0
                f0_est_dmg["B_prime"].append(pct)
                f0_est_dmg["C"].append(pct)

    auc, tpr5 = {}, {}
    for m in ("A", "B", "B_prime", "C"):
        auc[m], tpr5[m] = _roc_metrics(scores_null[m], scores_dmg[m], fpr_target=0.05)

    true_pct = damage_shift * 100.0
    bias = {
        m: float(np.mean(vals) - true_pct) for m, vals in f0_est_dmg.items()
    }
    return DamageBenchmarkResult(auc=auc, tpr_at_5pct_fpr=tpr5, f0_bias_pct=bias, n_reps=n_reps)
