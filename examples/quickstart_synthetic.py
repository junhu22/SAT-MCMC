#!/usr/bin/env python3
"""Quickstart synthetic demonstration of AD-BOMA and Fisher identifiability limits.

Runs entirely on synthetic data (no confidential field recordings required):
  1. Closed-form Fisher information analysis of the alpha-gamma degeneracy ridge
     over a 2.18-decade typhoon-like amplitude span (4.2 - 633 ug).
  2. Trace-PSD multi-Lorentzian recovery for three closely-spaced modes
     (TX2a, TX2b, TY2) with independent vs. shared-gamma BIC comparison.
  3. Baseline-only vs. all-window comparative damage detection (Methods A/B/B'/C).

Usage:
    python examples/quickstart_synthetic.py
"""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adboma import (
    SyntheticTowerGroundTruth,
    compute_bic,
    fisher_alpha_gamma_analysis,
    fit_closely_spaced_modes,
    generate_spectral_matrix,
    joint_amplitude_fit,
    run_damage_detection_benchmark,
    synthetic_typhoon_amplitudes,
)


def main() -> None:
    print("=== 1. Closed-Form Fisher Information: alpha-gamma Degeneracy Ridge ===")
    amps_typhoon = synthetic_typhoon_amplitudes(n_windows=141)
    report = fisher_alpha_gamma_analysis(
        amplitudes=amps_typhoon,
        f0=0.4561,
        alpha=0.054,
        gamma=0.26,
        sigma_f=4.2e-3,
        a_ref=100e-6,
    )
    print(f"Amplitude span          : {report.amplitude_decades:.2f} decades")
    print(f"Marginal corr(alpha, g) : {report.alpha_gamma_corr:+.4f} (f0 free -> strong degeneracy)")
    print(f"Cond. corr(alpha, g|f0) : {report.alpha_gamma_corr_fixed_f0:+.4f}")
    print(f"Fisher condition number : {report.condition_number:.2e}")

    print("\n=== 2. Closely-Spaced Modes: Trace-PSD Multi-Lorentzian Benchmark ===")
    gt = SyntheticTowerGroundTruth()
    phi = gt.mode_shapes(seed=42)
    amps_cs = np.geomspace(8e-6, 633e-6, 28)
    f_est = np.full((len(amps_cs), 3), np.nan)
    xi_est = np.full((len(amps_cs), 3), np.nan)
    f_prev = gt.f0[3:6].copy()

    for w, a_g in enumerate(amps_cs):
        freqs, s_hat = generate_spectral_matrix(
            gt, a_g=a_g, phi=phi, seed=100 + w, mode_indices=[3, 4, 5]
        )
        psd_trace = np.real(np.trace(s_hat, axis1=1, axis2=2))
        fit = fit_closely_spaced_modes(freqs, psd_trace, n_modes=3, f_init=f_prev)
        if fit["success"]:
            idx = np.argsort(fit["freqs"])
            f_sorted = fit["freqs"][idx]
            # Section 4.2 continuity criterion (2% max inter-window jump)
            if np.all(np.abs(f_sorted - f_prev) / f_prev < 0.02):
                f_est[w] = f_sorted
                xi_est[w] = fit["dampings"][idx]
                f_prev = f_sorted

    res_indep = joint_amplitude_fit(amps_cs, f_est, xi_est, n_modes=3, shared_gamma=False)
    res_shared = joint_amplitude_fit(amps_cs, f_est, xi_est, n_modes=3, shared_gamma=True)
    bic_indep = compute_bic(amps_cs, f_est, res_indep["freq"], n_modes=3)
    bic_shared = compute_bic(amps_cs, f_est, res_shared["freq"], n_modes=3)
    print(f"True f0 (TX2a/2b/TY2)   : {np.round(gt.f0[3:6], 4).tolist()} Hz")
    print(f"Recovered (shared g)    : {np.round(res_shared['freq']['f0'], 4).tolist()} Hz")
    print(f"Shared gamma estimate   : {res_shared['freq']['gamma_shared']:.3f} (true mean {gt.gamma_f[3:6].mean():.3f})")
    print(f"BIC (indep vs shared)   : {bic_indep:.1f} vs {bic_shared:.1f}")

    print("\n=== 3. Comparative Damage Detection (Baseline-Only Principle) ===")
    dmg = run_damage_detection_benchmark(n_reps=60, damage_shift=-0.02, seed=2026)
    for label, key in [
        ("Method A  (naive threshold)       ", "A"),
        ("Method B  (post-hoc, all windows) ", "B"),
        ("Method B' (post-hoc, baseline)    ", "B_prime"),
        ("Method C  (AD-BOMA, baseline)     ", "C"),
    ]:
        print(
            f"{label}: AUC = {dmg.auc[key]:.3f} | "
            f"TPR@5%FPR = {dmg.tpr_at_5pct_fpr[key]*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
