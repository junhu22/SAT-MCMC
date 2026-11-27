"""Trace-PSD multi-Lorentzian identification for closely-spaced modes (Section 2.4 & 4.2).

All synthetic ground-truth parameters match Table 4 of the MSSP article and
contain no confidential field recordings or site-identifying metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks


@dataclass
class SyntheticTowerGroundTruth:
    """Synthetic 6-mode tall-building benchmark ground truth (Table 4).

    Modes:
        TX1 (0.247 Hz), TY1 (0.284 Hz), R1 (0.447 Hz) — well-separated
        TX2a (0.851 Hz), TX2b (0.893 Hz), TY2 (0.926 Hz) — closely-spaced
    """

    a_ref: float = 100e-6  # 100 ug expressed in g
    f0: np.ndarray = field(
        default_factory=lambda: np.array([0.247, 0.284, 0.447, 0.851, 0.893, 0.926])
    )
    alpha_f: np.ndarray = field(
        default_factory=lambda: np.array([0.020, 0.025, 0.015, 0.018, 0.022, 0.020])
    )
    gamma_f: np.ndarray = field(
        default_factory=lambda: np.array([0.40, 0.45, 0.35, 0.42, 0.38, 0.44])
    )
    xi0: np.ndarray = field(
        default_factory=lambda: np.array([0.008, 0.004, 0.007, 0.006, 0.005, 0.007])
    )
    alpha_xi: np.ndarray = field(
        default_factory=lambda: np.array([0.0015, 0.0010, 0.0020, 0.0012, 0.0008, 0.0014])
    )
    n_ch: int = 15
    fs: float = 32.0
    nperseg: int = 4096

    @property
    def n_modes(self) -> int:
        return len(self.f0)

    def freq(self, a) -> np.ndarray:
        a_arr = np.atleast_1d(np.asarray(a, dtype=float))
        ratio = np.clip(a_arr / self.a_ref, 1e-6, None)
        return self.f0[None, :] * (1.0 - self.alpha_f[None, :] * ratio[:, None] ** self.gamma_f[None, :])

    def damp(self, a) -> np.ndarray:
        a_arr = np.atleast_1d(np.asarray(a, dtype=float))
        ratio = np.clip(a_arr / self.a_ref, 1e-6, None)
        return self.xi0[None, :] + self.alpha_xi[None, :] * np.log(ratio[:, None])

    def mode_shapes(self, seed: int = 42) -> np.ndarray:
        """Generate unit-normalised synthetic mode shapes (n_modes x n_ch)."""
        rng = np.random.RandomState(seed)
        phi = np.zeros((self.n_modes, self.n_ch))
        n_floors = self.n_ch // 3
        heights = np.linspace(0.2, 1.0, n_floors)
        for m in range(self.n_modes):
            for fl in range(n_floors):
                h = heights[fl]
                if m in (0, 3, 4):
                    phi[m, fl * 3 + 0] = h ** (m // 3 + 1) + 0.02 * rng.randn()
                    phi[m, fl * 3 + 1] = 0.05 * h * rng.randn()
                    phi[m, fl * 3 + 2] = 0.03 * h * rng.randn()
                elif m in (1, 5):
                    phi[m, fl * 3 + 0] = 0.05 * h * rng.randn()
                    phi[m, fl * 3 + 1] = h ** (m // 3 + 1) + 0.02 * rng.randn()
                    phi[m, fl * 3 + 2] = 0.03 * h * rng.randn()
                else:
                    phi[m, fl * 3 + 0] = 0.10 * h * rng.randn()
                    phi[m, fl * 3 + 1] = 0.10 * h * rng.randn()
                    phi[m, fl * 3 + 2] = h + 0.02 * rng.randn()
            phi[m] /= np.linalg.norm(phi[m])
        return phi


def sdof_transfer(f: np.ndarray, f_i: float, xi_i: float) -> np.ndarray:
    """SDOF transfer-function squared magnitude |H(f)|^2."""
    r = f / f_i
    return 1.0 / ((1.0 - r**2) ** 2 + (2.0 * xi_i * r) ** 2)


def generate_spectral_matrix(
    gt: SyntheticTowerGroundTruth,
    a_g: float,
    phi: np.ndarray,
    seed: int = 0,
    mode_indices: Optional[List[int]] = None,
    noise_level: float = 1.0,
    window_minutes: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a Wishart-noisy synthetic Welch PSD matrix for one window."""
    rng = np.random.RandomState(seed)
    n_ch = gt.n_ch
    n_seg = gt.nperseg
    df = gt.fs / n_seg
    freqs = np.arange(n_seg // 2 + 1) * df
    n_freq = len(freqs)

    if mode_indices is None:
        mode_indices = list(range(gt.n_modes))

    f_amp = gt.freq(a_g).ravel()
    xi_amp = gt.damp(a_g).ravel()

    s_modal = (a_g * 1e6) ** 2 * np.ones(gt.n_modes) * 1e-3
    s_e = noise_level * np.mean(s_modal) * 0.01

    s_true = np.zeros((n_freq, n_ch, n_ch), dtype=complex)
    for mi in mode_indices:
        h2 = sdof_transfer(freqs, f_amp[mi], float(np.clip(xi_amp[mi], 0.001, 0.1)))
        phi_i = phi[mi]
        s_true += s_modal[mi] * h2[:, None, None] * np.outer(phi_i, phi_i)[None, :, :]
    s_true += s_e * np.eye(n_ch)[None, :, :]

    n_samples = int(round(window_minutes * 60.0 * gt.fs))
    n_overlap = n_seg // 2
    n_avg = max(1, (n_samples - n_overlap) // (n_seg - n_overlap))

    # Vectorised Wishart simulation across frequency bins
    s_hat = np.zeros_like(s_true)
    eye = 1e-15 * np.eye(n_ch)
    for k in range(n_freq):
        try:
            chol = np.linalg.cholesky(s_true[k].real + eye)
            z = (rng.randn(n_ch, n_avg) + 1j * rng.randn(n_ch, n_avg)) / np.sqrt(2.0)
            x = chol @ z
            s_hat[k] = (x @ x.conj().T) / n_avg
        except np.linalg.LinAlgError:
            s_hat[k] = s_true[k]
    return freqs, s_hat


def multi_lorentzian(f: np.ndarray, *params) -> np.ndarray:
    """Sum of SDOF Lorentzian peaks plus constant background (Eq. 10)."""
    n_modes = (len(params) - 1) // 3
    result = np.full_like(f, params[-1], dtype=float)
    for i in range(n_modes):
        result = result + params[3 * i] * sdof_transfer(f, params[3 * i + 1], params[3 * i + 2])
    return result


def multi_lorentzian_log(f: np.ndarray, *params) -> np.ndarray:
    return np.log10(np.clip(multi_lorentzian(f, *params), 1e-30, None))


def fit_closely_spaced_modes(
    freqs: np.ndarray,
    psd_trace: np.ndarray,
    n_modes: int = 3,
    f_init: Optional[np.ndarray] = None,
    band: Tuple[float, float] = (0.80, 0.97),
) -> dict:
    """Simultaneously fit closely-spaced modes on the trace PSD in log10 scale."""
    mask = (freqs >= band[0]) & (freqs <= band[1])
    f_band = freqs[mask]
    psd_band = np.abs(psd_trace[mask])
    if len(f_band) < 3 * n_modes + 2:
        return {"success": False, "reason": "insufficient frequency points"}

    if f_init is None:
        peaks, _ = find_peaks(psd_band, distance=3, prominence=np.max(psd_band) * 0.01)
        if len(peaks) < n_modes:
            f_init = np.linspace(band[0] + 0.02, band[1] - 0.02, n_modes)
        else:
            top_idx = np.argsort(psd_band[peaks])[-n_modes:]
            f_init = np.sort(f_band[peaks[top_idx]])

    psd_max = float(np.max(psd_band))
    c_init = float(np.median(psd_band) * 0.1)
    p0, lo, hi = [], [], []
    for i in range(n_modes):
        p0.extend([psd_max * 0.3, float(f_init[i]), 0.005])
        lo.extend([0.0, band[0], 0.0005])
        hi.extend([psd_max * 10.0, band[1], 0.05])
    p0.append(c_init)
    lo.append(0.0)
    hi.append(psd_max)

    log_psd = np.log10(np.clip(psd_band, 1e-30, None))
    try:
        popt, pcov = curve_fit(
            multi_lorentzian_log,
            f_band,
            log_psd,
            p0=p0,
            bounds=(lo, hi),
            maxfev=20000,
            ftol=1e-12,
            xtol=1e-12,
        )
        psd_fit = multi_lorentzian(f_band, *popt)
        return {
            "freqs": np.array([popt[3 * i + 1] for i in range(n_modes)]),
            "dampings": np.array([popt[3 * i + 2] for i in range(n_modes)]),
            "amplitudes": np.array([popt[3 * i] for i in range(n_modes)]),
            "background": float(popt[-1]),
            "success": True,
            "popt": popt,
            "pcov": pcov,
            "f_band": f_band,
            "psd_band": psd_band,
            "psd_fit": psd_fit,
            "residual": float(np.sqrt(np.mean((np.log10(psd_band) - np.log10(psd_fit)) ** 2))),
        }
    except (RuntimeError, ValueError) as exc:
        return {"success": False, "reason": str(exc)}


def power_law_freq(a, f0: float, alpha: float, gamma: float, a_ref: float = 100e-6) -> np.ndarray:
    """Power-law amplitude-frequency relation (Eq. 3)."""
    ratio = np.clip(np.asarray(a, dtype=float) / a_ref, 1e-6, None)
    return f0 * (1.0 - alpha * ratio**gamma)


def log_linear_damp(a, xi0: float, alpha_xi: float, a_ref: float = 100e-6) -> np.ndarray:
    """Log-linear amplitude-damping relation (Eq. 4)."""
    ratio = np.clip(np.asarray(a, dtype=float) / a_ref, 1e-6, None)
    return xi0 + alpha_xi * np.log(ratio)


def joint_amplitude_fit(
    amplitudes: np.ndarray,
    freq_data: np.ndarray,
    damp_data: Optional[np.ndarray] = None,
    n_modes: int = 3,
    shared_gamma: bool = False,
    a_ref: float = 100e-6,
) -> dict:
    """Fit power-law frequency (independent or shared gamma) and log-linear damping."""
    if shared_gamma:
        def freq_model_shared(a_flat, *params):
            gamma = params[-1]
            out = np.empty(len(a_flat))
            per_mode = len(a_flat) // n_modes
            for i in range(n_modes):
                sl = slice(i * per_mode, (i + 1) * per_mode)
                ratio = np.clip(a_flat[sl] / a_ref, 1e-6, None)
                out[sl] = params[2 * i] * (1.0 - params[2 * i + 1] * ratio**gamma)
            return out

        a_stacked = np.tile(amplitudes, n_modes)
        f_stacked = freq_data.T.ravel()
        valid = ~np.isnan(f_stacked)
        p0, lo, hi = [], [], []
        for i in range(n_modes):
            f0_init = float(np.nanmedian(freq_data[:, i]))
            p0.extend([f0_init, 0.02])
            lo.extend([f0_init * 0.9, 0.0])
            hi.extend([f0_init * 1.1, 0.2])
        p0.append(0.4)
        lo.append(0.05)
        hi.append(2.0)
        try:
            popt, pcov = curve_fit(
                freq_model_shared, a_stacked[valid], f_stacked[valid], p0=p0, bounds=(lo, hi), maxfev=20000
            )
            g_sh = float(popt[-1])
            freq_result = {
                "f0": np.array([popt[2 * i] for i in range(n_modes)]),
                "alpha_f": np.array([popt[2 * i + 1] for i in range(n_modes)]),
                "gamma_f": np.full(n_modes, g_sh),
                "shared_gamma": True,
                "gamma_shared": g_sh,
                "pcov": pcov,
                "success": True,
            }
        except (RuntimeError, ValueError) as exc:
            freq_result = {"success": False, "reason": str(exc)}
    else:
        freq_result = {
            "f0": np.full(n_modes, np.nan),
            "alpha_f": np.full(n_modes, np.nan),
            "gamma_f": np.full(n_modes, np.nan),
            "shared_gamma": False,
            "success": True,
        }
        for i in range(n_modes):
            valid = ~np.isnan(freq_data[:, i])
            if int(np.sum(valid)) < 4:
                continue
            f0_init = float(np.median(freq_data[valid, i]))
            try:
                popt, _ = curve_fit(
                    lambda a, f0, alpha, gamma: power_law_freq(a, f0, alpha, gamma, a_ref),
                    amplitudes[valid],
                    freq_data[valid, i],
                    p0=[f0_init, 0.02, 0.4],
                    bounds=([f0_init * 0.9, 0.0, 0.05], [f0_init * 1.1, 0.3, 3.0]),
                    maxfev=10000,
                )
                freq_result["f0"][i] = popt[0]
                freq_result["alpha_f"][i] = popt[1]
                freq_result["gamma_f"][i] = popt[2]
            except (RuntimeError, ValueError):
                pass

    damp_result = None
    if damp_data is not None:
        damp_result = {
            "xi0": np.full(n_modes, np.nan),
            "alpha_xi": np.full(n_modes, np.nan),
            "success": True,
        }
        for i in range(n_modes):
            valid = ~np.isnan(damp_data[:, i])
            if int(np.sum(valid)) < 3:
                continue
            try:
                popt, _ = curve_fit(
                    lambda a, xi0, axi: log_linear_damp(a, xi0, axi, a_ref),
                    amplitudes[valid],
                    damp_data[valid, i],
                    p0=[float(np.median(damp_data[valid, i])), 0.001],
                    bounds=([0.0001, -0.01], [0.05, 0.05]),
                    maxfev=10000,
                )
                damp_result["xi0"][i] = popt[0]
                damp_result["alpha_xi"][i] = popt[1]
            except (RuntimeError, ValueError):
                pass

    return {"freq": freq_result, "damp": damp_result}


def compute_bic(
    amplitudes: np.ndarray, freq_data: np.ndarray, fit_result: dict, n_modes: int, a_ref: float = 100e-6
) -> float:
    """Bayesian information criterion for independent- vs shared-gamma fits."""
    n_valid = int(np.sum(~np.isnan(freq_data)))
    if not fit_result.get("success", False):
        return float(np.inf)
    rss = 0.0
    for i in range(n_modes):
        valid = ~np.isnan(freq_data[:, i])
        f_pred = power_law_freq(
            amplitudes[valid], fit_result["f0"][i], fit_result["alpha_f"][i], fit_result["gamma_f"][i], a_ref
        )
        rss += float(np.sum((freq_data[valid, i] - f_pred) ** 2))
    k = 2 * n_modes + 1 if fit_result.get("shared_gamma", False) else 3 * n_modes
    if rss <= 0 or n_valid <= k:
        return float(np.inf)
    return float(n_valid * np.log(rss / n_valid) + k * np.log(n_valid))
