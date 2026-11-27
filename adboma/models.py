"""Amplitude-dependent modal laws and BAYOMA Whittle spectral-matrix likelihood."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal
import torch
import torch.nn as nn


class AmplitudeModelA(nn.Module):
    """Linear amplitude dependence: f(a) = f0 - c_f a, xi(a) = xi0 + c_xi a."""

    def __init__(self, n_modes: int, a_ref: float = 1.0) -> None:
        super().__init__()
        self.n_modes = n_modes
        self.a_ref = a_ref
        self.log_f0 = nn.Parameter(torch.zeros(n_modes))
        self.log_c_f = nn.Parameter(torch.full((n_modes,), -10.0))
        self.log_xi0 = nn.Parameter(torch.full((n_modes,), -5.0))
        self.log_c_xi = nn.Parameter(torch.full((n_modes,), -10.0))

    def forward(self, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f0 = torch.exp(self.log_f0)
        c_f = torch.exp(self.log_c_f)
        xi0 = torch.exp(self.log_xi0)
        c_xi = torch.exp(self.log_c_xi)
        return (
            torch.clamp(f0 - c_f * a, min=1e-4),
            torch.clamp(xi0 + c_xi * a, min=1e-6, max=0.5),
        )


class AmplitudeModelB(nn.Module):
    """Log-linear amplitude dependence in both frequency and damping."""

    def __init__(self, n_modes: int, a_ref: float = 1e-4) -> None:
        super().__init__()
        self.n_modes = n_modes
        self.a_ref = a_ref
        self.log_f0 = nn.Parameter(torch.zeros(n_modes))
        self.log_alpha_f = nn.Parameter(torch.full((n_modes,), -6.0))
        self.log_xi0 = nn.Parameter(torch.full((n_modes,), -5.0))
        self.log_alpha_xi = nn.Parameter(torch.full((n_modes,), -6.0))

    def forward(self, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f0 = torch.exp(self.log_f0)
        alpha_f = torch.exp(self.log_alpha_f)
        xi0 = torch.exp(self.log_xi0)
        alpha_xi = torch.exp(self.log_alpha_xi)
        log_ratio = torch.log(torch.clamp(a / self.a_ref, min=1e-12))
        return (
            torch.clamp(f0 - alpha_f * log_ratio, min=1e-4),
            torch.clamp(xi0 + alpha_xi * log_ratio, min=1e-6, max=0.5),
        )


class AmplitudeModelC(nn.Module):
    """AD-BOMA parametric model (Eqs. 3-4): power-law frequency + log-linear damping.

    f_i(a)  = f_{i,0} * [1 - alpha_i^f * (a / a_ref)^{gamma_i^f}]
    xi_i(a) = xi_{i,0} + alpha_i^xi * ln(a / a_ref)
    """

    def __init__(self, n_modes: int, a_ref: float = 1e-4) -> None:
        super().__init__()
        self.n_modes = n_modes
        self.a_ref = a_ref
        self.log_f0 = nn.Parameter(torch.zeros(n_modes))
        self.logit_alpha_f = nn.Parameter(torch.full((n_modes,), -4.0))
        self.log_gamma_f = nn.Parameter(torch.zeros(n_modes))
        self.log_xi0 = nn.Parameter(torch.full((n_modes,), -5.0))
        self.log_alpha_xi = nn.Parameter(torch.full((n_modes,), -6.0))

    def forward(self, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f0 = torch.exp(self.log_f0)
        alpha_f = torch.sigmoid(self.logit_alpha_f)
        gamma_f = torch.exp(self.log_gamma_f)
        xi0 = torch.exp(self.log_xi0)
        alpha_xi = torch.exp(self.log_alpha_xi)
        a_ratio = torch.clamp(a / self.a_ref, min=1e-12)
        freqs = f0 * (1.0 - alpha_f * torch.pow(a_ratio, gamma_f))
        xis = xi0 + alpha_xi * torch.log(a_ratio)
        return torch.clamp(freqs, min=1e-4), torch.clamp(xis, min=1e-6, max=0.5)

    def get_params_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "f0": torch.exp(self.log_f0).detach(),
            "alpha_f": torch.sigmoid(self.logit_alpha_f).detach(),
            "gamma_f": torch.exp(self.log_gamma_f).detach(),
            "xi0": torch.exp(self.log_xi0).detach(),
            "alpha_xi": torch.exp(self.log_alpha_xi).detach(),
        }


@dataclass
class ModalBand:
    """Frequency band around a well-separated resonance."""

    mode_name: str
    center_freq: float
    bandwidth: float = 0.04

    def get_indices(self, freqs: np.ndarray) -> np.ndarray:
        return np.where(
            (freqs >= self.center_freq - self.bandwidth)
            & (freqs <= self.center_freq + self.bandwidth)
        )[0]


def compute_frf_squared(
    f_k: torch.Tensor, f_i: torch.Tensor, xi_i: torch.Tensor
) -> torch.Tensor:
    """SDOF transfer-function squared magnitude |H_i(f_k)|^2."""
    r = f_k / f_i
    denom = (1.0 - r**2) ** 2 + (2.0 * xi_i * r) ** 2
    return 1.0 / (denom + 1e-30)


@dataclass
class WindowCache:
    """Precomputed spectral matrix cache for one time window."""

    amplitude: float
    n_channels: int
    noise_floor: float
    freqs: torch.Tensor
    psd_real: torch.Tensor
    t_k: torch.Tensor
    freq_resolution: float


class FreqDomainLikelihood:
    """Plug-in Whittle spectral-matrix negative log-likelihood (Eqs. 1, 6-7).

    Notes on gradients (Section 5.4 of the paper):
        Because the closed-form moment estimators (S_hat_i, S_hat_e) are not
        profile maxima of Eq. (1), detaching them breaks the envelope-theorem
        premise and produces an incorrect gradient for the plug-in objective.
        By default ``detach_nuisance=False`` keeps exact autograd gradients
        through the plug-in objective; set ``detach_nuisance=True`` only when
        reproducing the historical diagnostic reported in Section 5.4.
    """

    def __init__(
        self,
        bands: List[ModalBand],
        fs: float = 32.0,
        nperseg: int = 4096,
        noverlap: Optional[int] = None,
        eval_bandwidth: float = 0.04,
        detach_nuisance: bool = False,
        fixed_bands: bool = True,
        device: str = "cpu",
    ) -> None:
        self.bands = bands
        self.n_modes = len(bands)
        self.fs = fs
        self.nperseg = nperseg
        self.noverlap = noverlap if noverlap is not None else nperseg // 2
        self.eval_bandwidth = eval_bandwidth
        self.detach_nuisance = detach_nuisance
        self.fixed_bands = fixed_bands
        self.device = device

        self.n_channels: Optional[int] = None
        self.amplitude: Optional[float] = None
        self.noise_floor: Optional[float] = None
        self._freqs: Optional[torch.Tensor] = None
        self._psd_real: Optional[torch.Tensor] = None
        self._t_k: Optional[torch.Tensor] = None
        self._freq_res: float = 0.0

    def precompute_from_psd(
        self, freqs: np.ndarray, psd: np.ndarray, amplitude: float
    ) -> WindowCache:
        """Build a WindowCache directly from a precomputed PSD matrix."""
        n_ch = psd.shape[1]
        freqs_t = torch.tensor(freqs, dtype=torch.float64, device=self.device)
        tr_all = np.real(np.trace(psd, axis1=1, axis2=2))
        noise_floor = float(np.median(tr_all / n_ch))
        psd_real = torch.tensor(psd.real, dtype=torch.float64, device=self.device)
        t_k = torch.diagonal(psd_real, dim1=1, dim2=2).sum(dim=1)
        freq_res = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
        return WindowCache(
            amplitude=amplitude,
            n_channels=n_ch,
            noise_floor=noise_floor,
            freqs=freqs_t,
            psd_real=psd_real,
            t_k=t_k,
            freq_resolution=freq_res,
        )

    def precompute_window(self, acc: np.ndarray, amplitude: float) -> WindowCache:
        """Estimate Welch cross-spectral density matrix and cache it."""
        n_ch = acc.shape[1]
        freqs, _ = sp_signal.csd(
            acc[:, 0], acc[:, 0], fs=self.fs, nperseg=self.nperseg, noverlap=self.noverlap
        )
        psd = np.zeros((len(freqs), n_ch, n_ch), dtype=complex)
        for i in range(n_ch):
            for j in range(i, n_ch):
                _, pij = sp_signal.csd(
                    acc[:, i], acc[:, j], fs=self.fs, nperseg=self.nperseg, noverlap=self.noverlap
                )
                psd[:, i, j] = pij
                if i != j:
                    psd[:, j, i] = np.conj(pij)
        return self.precompute_from_psd(freqs, psd, amplitude)

    def load_cache(self, cache: WindowCache) -> None:
        self.amplitude = cache.amplitude
        self.n_channels = cache.n_channels
        self.noise_floor = cache.noise_floor
        self._freqs = cache.freqs
        self._psd_real = cache.psd_real
        self._t_k = cache.t_k
        self._freq_res = cache.freq_resolution

    def _select_band(self, mode_idx: int, f_i: torch.Tensor) -> Optional[torch.Tensor]:
        if self.fixed_bands:
            b = self.bands[mode_idx]
            center, half_w = b.center_freq, b.bandwidth
        else:
            center, half_w = f_i.detach().item(), self.eval_bandwidth
        mask = (self._freqs >= center - half_w) & (self._freqs <= center + half_w)
        idx = torch.where(mask)[0]
        return idx if len(idx) > 0 else None

    def _moment_nuisance(
        self, idx: torch.Tensor, H2: torch.Tensor, phi_i: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        S_real = self._psd_real[idx]
        t_k = self._t_k[idx]
        n_ch = self.n_channels
        phi_use = phi_i.detach() if self.detach_nuisance else phi_i
        H2_use = H2.detach() if self.detach_nuisance else H2

        d_k = torch.einsum("i,kij,j->k", phi_use, S_real, phi_use)
        phi_norm_sq = torch.sum(phi_use**2)
        se = torch.clamp(
            torch.mean((t_k - d_k) / max(n_ch - 1, 1)), min=self.noise_floor * 0.01
        )
        si_per_bin = (d_k - se * phi_norm_sq) / (H2_use * (phi_norm_sq**2) + 1e-30)
        si = torch.clamp(torch.mean(si_per_bin), min=1e-30)
        if self.detach_nuisance:
            return se.detach(), si.detach()
        return se, si

    def nll_single_mode(
        self, mode_idx: int, f_i: torch.Tensor, xi_i: torch.Tensor, phi_i: torch.Tensor
    ) -> torch.Tensor:
        idx = self._select_band(mode_idx, f_i)
        if idx is None:
            return torch.tensor(0.0, dtype=torch.float64, device=self.device)
        f_k = self._freqs[idx]
        t_k = self._t_k[idx]
        S_real = self._psd_real[idx]
        n_ch = self.n_channels

        H2 = compute_frf_squared(f_k, f_i, xi_i)
        d_k = torch.einsum("i,kij,j->k", phi_i, S_real, phi_i)
        q = torch.sum(phi_i**2)
        se, si = self._moment_nuisance(idx, H2, phi_i)

        rho_k = si * H2 * q
        log_det = (n_ch - 1) * torch.log(se) + torch.log(se + rho_k)
        trace_term = t_k / se - si * H2 * d_k / (se * (se + rho_k))
        return torch.sum(log_det + trace_term)

    def nll(self, amp_model: nn.Module, phi: torch.Tensor) -> torch.Tensor:
        a = torch.tensor(self.amplitude, dtype=torch.float64, device=self.device)
        freqs, xis = amp_model(a)
        total = torch.tensor(0.0, dtype=torch.float64, device=self.device)
        for i in range(self.n_modes):
            total = total + self.nll_single_mode(i, freqs[i], xis[i], phi[i])
        return total
