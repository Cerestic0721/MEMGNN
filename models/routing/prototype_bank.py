"""Prototype bank with gradient and EMA update modes."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from torch.nn.init import xavier_uniform_


class PrototypeBank(nn.Module):
    """Maintain K prototype vectors for the prototype router."""

    def __init__(
        self,
        num_prototypes: int,
        hidden_dim: int,
        proto_update: str = "grad",
        ema_beta: float = 0.03,
        ema_normalize_proto: bool = True,
        ema_detach: bool = True,
        ema_init: str = "random",
        ema_min_count: float = 1e-8,
        ema_reinit_dead: bool = False,
        ema_dead_threshold: float = 1e-4,
        ema_reinit_patience: int = 20,
        proto_init_mode: str = "default",
        proto_init_gain: float = 1.0,
        use_proto_orthogonal_constraint: bool = False,
        proto_orth_constraint_type: str = "none",
        proto_orth_lambda: float = 0.0,
        proto_orth_every: int = 1,
        proto_orth_normalize: bool = True,
        proto_orth_target_norm: float = -1.0,
        seed: int = 123,
    ):
        super().__init__()
        if num_prototypes <= 0:
            raise ValueError(f"num_prototypes must be positive, got {num_prototypes}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if proto_update not in ("grad", "ema"):
            raise ValueError("proto_update must be 'grad' or 'ema'")
        if ema_init not in ("random", "sample_h", "farthest_h", "kmeans_h"):
            raise ValueError(
                "ema_init must be random | sample_h | farthest_h | kmeans_h"
            )
        if proto_init_mode not in (
            "default",
            "gaussian_normalized",
            "gaussian_scaled",
            "qr_orthogonal",
        ):
            raise ValueError(
                "proto_init_mode must be default | gaussian_normalized | gaussian_scaled | qr_orthogonal"
            )
        if proto_init_gain <= 0:
            raise ValueError("proto_init_gain must be positive")
        if proto_orth_constraint_type not in ("none", "soft_repulsion"):
            raise ValueError("proto_orth_constraint_type must be none | soft_repulsion")
        if proto_orth_every <= 0:
            raise ValueError("proto_orth_every must be positive")

        self.K = num_prototypes
        self.d = hidden_dim
        self.proto_update = proto_update
        self.ema_beta = float(ema_beta)
        self.ema_normalize_proto = bool(ema_normalize_proto)
        self.ema_detach = bool(ema_detach)
        self.ema_init = ema_init
        self.ema_min_count = float(ema_min_count)
        self.ema_reinit_dead = bool(ema_reinit_dead)
        self.ema_dead_threshold = float(ema_dead_threshold)
        self.ema_reinit_patience = int(ema_reinit_patience)
        self.proto_init_mode = proto_init_mode
        self.proto_init_gain = float(proto_init_gain)
        self.use_proto_orthogonal_constraint = bool(use_proto_orthogonal_constraint)
        self.proto_orth_constraint_type = proto_orth_constraint_type
        self.proto_orth_lambda = float(proto_orth_lambda)
        self.proto_orth_every = int(proto_orth_every)
        self.proto_orth_normalize = bool(proto_orth_normalize)
        self.proto_orth_target_norm = float(proto_orth_target_norm)
        self.seed = int(seed)
        self._sample_offset = 0
        self._ema_update_count = 0
        self.proto_orth_update_count = 0
        self.strict_orthogonal_possible = (
            proto_init_mode == "qr_orthogonal" and num_prototypes <= hidden_dim
        )

        initial = self._initial_prototypes(num_prototypes, hidden_dim, proto_init_mode)

        if proto_update == "grad":
            self.prototypes = nn.Parameter(initial)
        else:
            self.register_buffer("prototypes", initial)

        initialized = ema_init == "random" or proto_update == "grad"
        self.register_buffer(
            "_ema_initialized",
            torch.tensor(initialized, dtype=torch.bool),
        )
        self.register_buffer(
            "_dead_steps",
            torch.zeros(num_prototypes, dtype=torch.long),
        )

    def forward(self) -> torch.Tensor:
        return self.prototypes

    def _initial_prototypes(
        self,
        num_prototypes: int,
        hidden_dim: int,
        proto_init_mode: str,
    ) -> torch.Tensor:
        if proto_init_mode == "default":
            initial = torch.empty(num_prototypes, hidden_dim)
            xavier_uniform_(initial)
            return F.normalize(initial, p=2, dim=-1)

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        if proto_init_mode in ("gaussian_normalized", "gaussian_scaled"):
            initial = torch.randn(num_prototypes, hidden_dim, generator=generator)
            gain = self.proto_init_gain if proto_init_mode == "gaussian_scaled" else 1.0
            return F.normalize(initial, p=2, dim=-1) * gain

        if num_prototypes > hidden_dim:
            warnings.warn(
                "K > hidden_dim, strict row-wise orthogonality is impossible. "
                "Falling back to gaussian_normalized prototype initialization.",
                UserWarning,
                stacklevel=2,
            )
            initial = torch.randn(num_prototypes, hidden_dim, generator=generator)
            return F.normalize(initial, p=2, dim=-1)

        gaussian = torch.randn(hidden_dim, num_prototypes, generator=generator)
        q, r = torch.linalg.qr(gaussian)
        signs = torch.sign(torch.diag(r))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q = q * signs.unsqueeze(0)
        return q[:, :num_prototypes].T.contiguous()

    @torch.no_grad()
    def orthogonality_stats(self) -> dict:
        p = F.normalize(self.prototypes.detach(), p=2, dim=-1)
        gram = p @ p.T
        eye = torch.eye(gram.size(0), dtype=torch.bool, device=gram.device)
        offdiag = gram[~eye].abs()
        return {
            "prototype_orthogonality_error": float(
                torch.linalg.matrix_norm(gram - torch.eye(gram.size(0), device=gram.device)).item()
                / max(1, gram.size(0))
            ),
            "prototype_max_offdiag_cos": float(offdiag.max().item()) if offdiag.numel() else 0.0,
            "prototype_mean_abs_offdiag_cos": float(offdiag.mean().item()) if offdiag.numel() else 0.0,
        }

    @property
    def ema_initialized(self) -> bool:
        return bool(self._ema_initialized.item())

    def ensure_initialized(self, h: torch.Tensor, force: bool = False) -> None:
        if self.proto_update != "ema":
            return
        if self.ema_initialized and not force:
            return
        with torch.no_grad():
            h_source = h.detach() if self.ema_detach else h
            if self.ema_init == "random":
                proto = self.prototypes.detach().clone()
            elif self.ema_init == "sample_h":
                proto = self._init_sample_h(h_source)
            elif self.ema_init == "farthest_h":
                proto = self._init_farthest_h(h_source)
            else:
                proto = self._init_kmeans_h(h_source)
            if self.ema_normalize_proto:
                proto = F.normalize(proto, p=2, dim=-1)
            self.prototypes.copy_(proto)
            self._ema_initialized.fill_(True)
            self._dead_steps.zero_()

    def update_ema(self, h: torch.Tensor, q: torch.Tensor) -> dict:
        if self.proto_update != "ema":
            return {"ema_update_delta": 0.0, "dead_proto_count": 0}

        with torch.no_grad():
            if self.ema_detach:
                h = h.detach()
                q = q.detach()
            self.ensure_initialized(h)

            old = self.prototypes.detach().clone()
            count = q.sum(dim=0)
            weighted_sum = q.T @ h
            mu = weighted_sum / count.clamp(min=self.ema_min_count).unsqueeze(-1)
            active = count > self.ema_min_count

            new = old.clone()
            if active.any():
                updated = (1.0 - self.ema_beta) * old[active] + self.ema_beta * mu[active]
                new[active] = updated
            if self.ema_normalize_proto:
                new = F.normalize(new, p=2, dim=-1)

            usage = count / count.sum().clamp(min=self.ema_min_count)
            dead_now = usage < self.ema_dead_threshold
            self._dead_steps = torch.where(
                dead_now,
                self._dead_steps + 1,
                torch.zeros_like(self._dead_steps),
            )
            if self.ema_reinit_dead:
                reinit_mask = self._dead_steps >= self.ema_reinit_patience
                if reinit_mask.any():
                    replacements = self._replacement_from_h(h, int(reinit_mask.sum().item()))
                    new[reinit_mask] = replacements.to(new.device, new.dtype)
                    self._dead_steps[reinit_mask] = 0

            self.prototypes.copy_(new)
            self._ema_update_count += 1
            orth_stats = {"proto_orth_update_count": self.proto_orth_update_count}
            if self._ema_update_count % self.proto_orth_every == 0:
                orth_stats = self.apply_orthogonal_constraint()
            denom = old.norm().clamp(min=self.ema_min_count)
            delta = (self.prototypes.detach() - old).norm() / denom
            stats = {
                "ema_update_delta": float(delta.item()),
                "dead_proto_count": int(dead_now.sum().item()),
            }
            stats.update(orth_stats)
            return stats

    @torch.no_grad()
    def apply_orthogonal_constraint(self) -> dict:
        if not self.use_proto_orthogonal_constraint:
            return {"proto_orth_update_count": self.proto_orth_update_count}
        if self.proto_orth_constraint_type == "none" or self.proto_orth_lambda <= 0.0:
            return {"proto_orth_update_count": self.proto_orth_update_count}
        if self.proto_orth_constraint_type != "soft_repulsion":
            raise ValueError("Only soft_repulsion prototype orthogonal constraint is implemented")

        p = self.prototypes.detach()
        old_norm = p.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        p_norm = F.normalize(p, p=2, dim=-1)
        gram = p_norm @ p_norm.T
        eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
        repulsion_direction = (gram - eye) @ p_norm
        new = p - self.proto_orth_lambda * repulsion_direction
        if self.proto_orth_normalize:
            if self.proto_orth_target_norm > 0:
                target_norm = torch.full_like(old_norm, self.proto_orth_target_norm)
            elif self.proto_init_mode == "gaussian_scaled":
                target_norm = torch.full_like(old_norm, self.proto_init_gain)
            else:
                target_norm = old_norm.mean().expand_as(old_norm)
            new = F.normalize(new, p=2, dim=-1) * target_norm
        self.prototypes.copy_(new)
        self.proto_orth_update_count += 1
        return {"proto_orth_update_count": self.proto_orth_update_count}

    def _generator(self, device: torch.device) -> torch.Generator:
        generator = torch.Generator(device=device)
        generator.manual_seed(self.seed + self._sample_offset)
        self._sample_offset += 1
        return generator

    def _init_sample_h(self, h: torch.Tensor) -> torch.Tensor:
        n = h.size(0)
        generator = self._generator(h.device)
        if n >= self.K:
            idx = torch.randperm(n, device=h.device, generator=generator)[: self.K]
        else:
            idx = torch.randint(0, n, (self.K,), device=h.device, generator=generator)
        return h[idx].clone()

    def _init_farthest_h(self, h: torch.Tensor) -> torch.Tensor:
        h_norm = F.normalize(h, p=2, dim=-1)
        n = h_norm.size(0)
        generator = self._generator(h.device)
        first = torch.randint(0, n, (1,), device=h.device, generator=generator)
        selected = [int(first.item())]
        min_dist = 1.0 - (h_norm @ h_norm[selected[0]].unsqueeze(-1)).squeeze(-1)
        for _ in range(1, self.K):
            next_idx = int(torch.argmax(min_dist).item())
            selected.append(next_idx)
            dist = 1.0 - (h_norm @ h_norm[next_idx].unsqueeze(-1)).squeeze(-1)
            min_dist = torch.minimum(min_dist, dist)
        return h[selected].clone()

    def _init_kmeans_h(self, h: torch.Tensor, iters: int = 10) -> torch.Tensor:
        centers = self._init_sample_h(h)
        for _ in range(iters):
            scores = h @ centers.T
            assign = scores.argmax(dim=-1)
            new_centers = centers.clone()
            for k in range(self.K):
                mask = assign == k
                if mask.any():
                    new_centers[k] = h[mask].mean(dim=0)
                else:
                    new_centers[k] = self._init_sample_h(h)[0]
            centers = new_centers
        return centers

    def _replacement_from_h(self, h: torch.Tensor, count: int) -> torch.Tensor:
        if self.ema_init in ("farthest_h", "kmeans_h"):
            proto = self._init_farthest_h(h)
            return F.normalize(proto[:count], p=2, dim=-1)
        proto = self._init_sample_h(h)[:count]
        return F.normalize(proto, p=2, dim=-1)

    def extra_repr(self) -> str:
        return f"K={self.K}, d={self.d}, proto_update={self.proto_update}"
