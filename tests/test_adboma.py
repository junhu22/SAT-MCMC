"""Unit tests for the AD-BOMA package."""

import numpy as np
import torch

from adboma import (
    AmplitudeModelC,
    FreqDomainLikelihood,
    ModalBand,
    RealNVPFlow,
    SyntheticTowerGroundTruth,
    empirical_staleness,
    fisher_alpha_gamma_analysis,
    fit_closely_spaced_modes,
    generate_spectral_matrix,
    posterior_contraction_ratio,
    run_damage_detection_benchmark,
    staleness_linear_bound,
    synthetic_typhoon_amplitudes,
)


def test_fisher_alpha_gamma_degeneracy_ridge():
    amps = synthetic_typhoon_amplitudes(n_windows=141)
    rep = fisher_alpha_gamma_analysis(
        amplitudes=amps, f0=0.4561, alpha=0.054, gamma=0.26, sigma_f=4.2e-3
    )
    assert rep.amplitude_decades > 2.1
    assert rep.alpha_gamma_corr < -0.95


def test_posterior_contraction_criterion():
    k_pass, ok_pass = posterior_contraction_ratio(sigma_post=0.2, sigma_prior=1.0)
    k_fail, ok_fail = posterior_contraction_ratio(sigma_post=0.5, sigma_prior=1.0)
    assert ok_pass and k_pass < 0.3163
    assert (not ok_fail) and k_fail > 0.3163


def test_empirical_staleness_subadditive_bound():
    rng = np.random.default_rng(7)
    lw0 = rng.normal(0.0, 0.2, size=50)
    deltas = [rng.normal(0.0, 0.3, size=50) for _ in range(4)]
    lw_final = lw0 + sum(deltas)
    s0 = empirical_staleness(lw0)
    st = empirical_staleness(lw_final)
    bound = staleness_linear_bound(s0, deltas)
    assert st <= bound + 1e-12


def test_realnvp_invertibility():
    torch.manual_seed(0)
    flow = RealNVPFlow(dim=6, n_layers=4, hidden_dim=32)
    z = torch.randn(12, 6)
    with torch.no_grad():
        theta, ld1 = flow.forward(z)
        z_rec, ld2 = flow.inverse(theta)
    assert torch.allclose(z, z_rec, atol=1e-5)
    assert torch.allclose(ld1 + ld2, torch.zeros_like(ld1), atol=1e-5)


def test_likelihood_autograd_matches_central_difference():
    gt = SyntheticTowerGroundTruth()
    phi_np = gt.mode_shapes(seed=42)[:1]
    freqs, psd = generate_spectral_matrix(gt, a_g=50e-6, phi=gt.mode_shapes(seed=42), seed=3, mode_indices=[0])
    bands = [ModalBand("TX1", center_freq=0.247, bandwidth=0.04)]
    lik = FreqDomainLikelihood(bands=bands, detach_nuisance=False, fixed_bands=True)
    lik.load_cache(lik.precompute_from_psd(freqs, psd, amplitude=50e-6))

    model = AmplitudeModelC(n_modes=1, a_ref=100e-6).double()
    with torch.no_grad():
        model.log_f0.fill_(np.log(0.247))
    phi_t = torch.tensor(phi_np, dtype=torch.float64)

    nll = lik.nll(model, phi_t)
    grad_auto = torch.autograd.grad(nll, model.log_f0)[0].item()

    eps = 1e-6
    with torch.no_grad():
        model.log_f0.add_(eps)
        nll_p = lik.nll(model, phi_t).item()
        model.log_f0.sub_(2 * eps)
        nll_m = lik.nll(model, phi_t).item()
    grad_fd = (nll_p - nll_m) / (2 * eps)
    assert abs(grad_auto - grad_fd) / max(abs(grad_fd), 1e-8) < 1e-4


def test_closely_spaced_trace_psd_recovery():
    gt = SyntheticTowerGroundTruth()
    phi = gt.mode_shapes(seed=42)
    freqs, s_hat = generate_spectral_matrix(gt, a_g=30e-6, phi=phi, seed=11, mode_indices=[3, 4, 5])
    psd_trace = np.real(np.trace(s_hat, axis1=1, axis2=2))
    res = fit_closely_spaced_modes(freqs, psd_trace, n_modes=3, f_init=gt.f0[3:6])
    assert res["success"]
    f_true = gt.freq(30e-6).ravel()[3:6]
    rel_err = np.max(np.abs(np.sort(res["freqs"]) - f_true) / f_true)
    assert rel_err < 0.015


def test_baseline_only_damage_detection_beats_all_window():
    res = run_damage_detection_benchmark(n_reps=30, damage_shift=-0.02, seed=123)
    assert res.tpr_at_5pct_fpr["C"] >= res.tpr_at_5pct_fpr["B"]
    assert res.auc["C"] > res.auc["A"]
