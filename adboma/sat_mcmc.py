"""SAT-MCMC: RealNVP transport map and latent-space HMC kernel (Section 3.2)."""

from __future__ import annotations

from typing import Callable, Tuple

import torch
import torch.nn as nn


class AffineCouplingLayer(nn.Module):
    """Single RealNVP affine coupling layer."""

    def __init__(self, dim: int, mask: torch.Tensor, hidden_dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.register_buffer("mask", mask.bool())
        n_in = int(self.mask.sum().item())
        n_out = dim - n_in

        self.s_net = nn.Sequential(
            nn.Linear(n_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_out),
            nn.Tanh(),
        )
        self.t_net = nn.Sequential(
            nn.Linear(n_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_out),
        )
        self.s_scale = nn.Parameter(torch.full((1,), 0.5))

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_a = z[:, self.mask]
        z_b = z[:, ~self.mask]
        s = self.s_net(z_a) * self.s_scale
        t = self.t_net(z_a)
        theta = torch.empty_like(z)
        theta[:, self.mask] = z_a
        theta[:, ~self.mask] = z_b * torch.exp(s) + t
        return theta, s.sum(dim=-1)

    def inverse(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_a = theta[:, self.mask]
        z_b = theta[:, ~self.mask]
        s = self.s_net(z_a) * self.s_scale
        t = self.t_net(z_a)
        z = torch.empty_like(theta)
        z[:, self.mask] = z_a
        z[:, ~self.mask] = (z_b - t) * torch.exp(-s)
        return z, -s.sum(dim=-1)


class RealNVPFlow(nn.Module):
    """Invertible RealNVP transport map T: z -> theta."""

    def __init__(self, dim: int, n_layers: int = 6, hidden_dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        layers = []
        for i in range(n_layers):
            mask = torch.zeros(dim, dtype=torch.bool)
            if i % 2 == 0:
                mask[::2] = True
            else:
                mask[1::2] = True
            layers.append(AffineCouplingLayer(dim, mask, hidden_dim=hidden_dim))
        self.layers = nn.ModuleList(layers)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_det = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        x = z
        for layer in self.layers:
            x, ld = layer.forward(x)
            log_det = log_det + ld
        return x, log_det

    def inverse(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_det = torch.zeros(theta.shape[0], device=theta.device, dtype=theta.dtype)
        z = theta
        for layer in reversed(self.layers):
            z, ld = layer.inverse(z)
            log_det = log_det + ld
        return z, log_det


class LatentHMC:
    """Metropolis-corrected HMC kernel operating in transport-mapped z-space."""

    def __init__(
        self,
        log_target_theta: Callable[[torch.Tensor], torch.Tensor],
        flow: RealNVPFlow,
        step_size: float = 0.1,
        n_leapfrog: int = 10,
    ) -> None:
        self.log_target = log_target_theta
        self.flow = flow.eval()
        self.step_size = step_size
        self.n_leapfrog = n_leapfrog

    def _potential_and_grad(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_req = z.detach().requires_grad_(True)
        theta, log_det = self.flow.forward(z_req.unsqueeze(0))
        lp = self.log_target(theta.squeeze(0)) + log_det.squeeze(0)
        grad = torch.autograd.grad(lp, z_req)[0]
        return lp.detach(), grad.detach()

    def sample(
        self, z_init: torch.Tensor, n_samples: int = 200, n_warmup: int = 50
    ) -> Tuple[torch.Tensor, float]:
        z = z_init.clone().detach()
        lp, g = self._potential_and_grad(z)
        eps = self.step_size
        chain = []
        accepted = 0

        for step in range(-n_warmup, n_samples):
            p = torch.randn_like(z)
            h0 = -lp + 0.5 * (p**2).sum()

            q_new = z.clone()
            p_new = p + 0.5 * eps * g
            for lf in range(self.n_leapfrog):
                q_new = q_new + eps * p_new
                lp_new, g_new = self._potential_and_grad(q_new)
                if lf < self.n_leapfrog - 1:
                    p_new = p_new + eps * g_new
            p_new = p_new + 0.5 * eps * g_new
            h1 = -lp_new + 0.5 * (p_new**2).sum()

            if torch.isfinite(h1) and torch.log(torch.rand(1)).item() < (h0 - h1).item():
                z, lp, g = q_new, lp_new, g_new
                if step >= 0:
                    accepted += 1
            if step >= 0:
                chain.append(z.clone())

        z_stack = torch.stack(chain)
        with torch.no_grad():
            theta_chain, _ = self.flow.forward(z_stack)
        return theta_chain, accepted / max(n_samples, 1)
