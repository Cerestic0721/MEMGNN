"""Unified backbone + optional prototype routing model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

from .routing import GlobalAggregator, PrototypeBank, SoftAssigner, TopKRouter
from .fusion import FusionModule
from .heads import NodeClassifier
from utils.config import ModelConfig


class _RoutingLayer(nn.Module):
    """One prototype routing layer sharing a PrototypeBank."""

    def __init__(self, cfg: ModelConfig, proto_bank: PrototypeBank):
        super().__init__()
        d = cfg.hidden_dim
        if not 0.0 <= cfg.assign_dropout < 1.0:
            raise ValueError(
                f"assign_dropout must be in [0, 1), got {cfg.assign_dropout}"
            )
        self.proto_bank = proto_bank
        self.assigner = SoftAssigner(d, cfg.num_prototypes, cfg.assign_type)
        self.topk_router = TopKRouter(cfg.topk_assign) if cfg.use_topk else None
        self.aggregator = GlobalAggregator(cfg.aggr_mode)
        self.assignment_tau = float(cfg.assignment_tau)
        if self.assignment_tau <= 0.0:
            raise ValueError("assignment_tau must be > 0")
        self.use_measure_space = bool(cfg.use_measure_space)
        self.measure_transform_type = cfg.measure_transform_type
        self.measure_apply_mode = cfg.measure_apply_mode
        self.measure_seed = int(cfg.measure_seed)
        self.measure_orthogonal_eps = float(cfg.measure_orthogonal_eps)
        if self.measure_transform_type not in (
            "identity",
            "frozen_qr_orthogonal",
            "frozen_hadamard_sign",
        ):
            raise ValueError(
                "measure_transform_type must be identity | frozen_qr_orthogonal | frozen_hadamard_sign"
            )
        if self.measure_apply_mode not in (
            "none",
            "route_only",
            "context_only",
            "route_and_context",
        ):
            raise ValueError(
                "measure_apply_mode must be none | route_only | context_only | route_and_context"
            )
        measure_matrix = self._build_measure_matrix(d)
        self.register_buffer("measure_matrix", measure_matrix)
        error = torch.linalg.matrix_norm(measure_matrix.T @ measure_matrix - torch.eye(d))
        self.register_buffer("measure_orthogonal_error", error.detach().clone())
        self.assign_dropout = cfg.assign_dropout
        self.ema_context_source = cfg.ema_context_source
        self.use_mixture_pi = bool(cfg.use_mixture_pi)
        self.use_dirichlet_pi = bool(cfg.use_dirichlet_pi)
        self.lambda_pi = float(cfg.lambda_pi)
        self.dirichlet_alpha = float(cfg.dirichlet_alpha)
        self.pi_update_source = cfg.pi_update_source
        self.pi_update_momentum = float(cfg.pi_update_momentum)
        self.pi_warmup_epochs = int(cfg.pi_warmup_epochs)
        self.pi_update_interval = int(cfg.pi_update_interval)
        self.pi_eps = float(cfg.pi_eps)
        self.log_pi_clamp_min = float(cfg.log_pi_clamp_min)
        self.log_pi_clamp_max = float(cfg.log_pi_clamp_max)
        if self.pi_update_source not in ("dense", "sparse"):
            raise ValueError("pi_update_source must be 'dense' or 'sparse'")
        if self.dirichlet_alpha < 0:
            raise ValueError("dirichlet_alpha must be non-negative")
        if not 0.0 <= self.pi_update_momentum < 1.0:
            raise ValueError("pi_update_momentum must be in [0, 1)")
        if self.pi_update_interval <= 0:
            raise ValueError("pi_update_interval must be positive")
        if self.pi_warmup_epochs < 0:
            raise ValueError("pi_warmup_epochs must be non-negative")
        if self.log_pi_clamp_min > self.log_pi_clamp_max:
            raise ValueError("log_pi_clamp_min cannot exceed log_pi_clamp_max")
        self.register_buffer(
            "prototype_pi",
            torch.full((cfg.num_prototypes,), 1.0 / cfg.num_prototypes),
        )
        self.register_buffer(
            "active_proto_mask",
            torch.ones(cfg.num_prototypes, dtype=torch.bool),
            persistent=False,
        )

    def set_active_proto_mask(self, mask: torch.Tensor | None) -> None:
        if mask is None:
            self.clear_active_proto_mask()
            return
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.active_proto_mask.device)
        if mask.numel() != self.active_proto_mask.numel():
            raise ValueError(
                f"active_proto_mask must have shape [{self.active_proto_mask.numel()}], "
                f"got {tuple(mask.shape)}"
            )
        if int(mask.sum().item()) <= 0:
            raise ValueError("active_proto_mask must keep at least one prototype")
        self.active_proto_mask.copy_(mask.reshape_as(self.active_proto_mask))

    def clear_active_proto_mask(self) -> None:
        self.active_proto_mask.fill_(True)

    def _masked_logits(self, logits: torch.Tensor) -> torch.Tensor:
        mask = self.active_proto_mask.to(device=logits.device)
        if bool(mask.all().item()):
            return logits
        return logits.masked_fill(~mask.unsqueeze(0), torch.finfo(logits.dtype).min)

    def _build_measure_matrix(self, hidden_dim: int) -> torch.Tensor:
        if not self.use_measure_space or self.measure_transform_type == "identity":
            return torch.eye(hidden_dim)
        if self.measure_transform_type == "frozen_qr_orthogonal":
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.measure_seed)
            gaussian = torch.randn(hidden_dim, hidden_dim, generator=generator)
            q, r = torch.linalg.qr(gaussian)
            signs = torch.sign(torch.diag(r))
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            return q * signs.unsqueeze(0)
        if hidden_dim & (hidden_dim - 1) != 0:
            raise ValueError(
                "frozen_hadamard_sign requires hidden_dim to be a power of two"
            )
        hadamard = torch.tensor([[1.0]])
        while hadamard.size(0) < hidden_dim:
            hadamard = torch.cat(
                [
                    torch.cat([hadamard, hadamard], dim=1),
                    torch.cat([hadamard, -hadamard], dim=1),
                ],
                dim=0,
            )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.measure_seed)
        signs = torch.randint(0, 2, (hidden_dim,), generator=generator, dtype=torch.float32)
        signs = signs.mul_(2.0).sub_(1.0)
        return (hadamard / hidden_dim**0.5) * signs.unsqueeze(0)

    def _transformed_prototypes(self, p: torch.Tensor) -> torch.Tensor:
        if not self.use_measure_space or self.measure_transform_type == "identity":
            return p
        return p @ self.measure_matrix.to(device=p.device, dtype=p.dtype)

    def route_prototypes(self, p: torch.Tensor) -> torch.Tensor:
        if self.measure_apply_mode in ("route_only", "route_and_context"):
            return self._transformed_prototypes(p)
        return p

    def context_prototypes(self, p: torch.Tensor) -> torch.Tensor:
        if self.measure_apply_mode in ("context_only", "route_and_context"):
            return self._transformed_prototypes(p)
        return p

    def route_logits(self, h: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.assigner.logits(h, self.route_prototypes(p))

    def log_pi_bias(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pi = self.prototype_pi.to(device=device, dtype=dtype)
        return torch.log(pi + self.pi_eps).clamp(
            min=self.log_pi_clamp_min,
            max=self.log_pi_clamp_max,
        )

    def compute_assignment(self, h: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        logits = self.route_logits(h, p) / self.assignment_tau
        if self.use_mixture_pi and self.lambda_pi != 0.0:
            logits = logits + self.lambda_pi * self.log_pi_bias(
                device=logits.device,
                dtype=logits.dtype,
            )
        logits = self._masked_logits(logits)
        return F.softmax(logits, dim=-1)

    def _topk_assign(self, assign: torch.Tensor) -> torch.Tensor | None:
        if self.topk_router is None:
            return None
        if self.topk_router.topk > self.active_proto_mask.numel():
            raise ValueError(
                f"topk_assign={self.topk_router.topk} cannot exceed "
                f"num_prototypes={self.active_proto_mask.numel()}"
            )
        active_count = int(self.active_proto_mask.sum().item())
        topk = min(self.topk_router.topk, active_count)
        if topk == self.topk_router.topk:
            return self.topk_router(assign)
        _, topk_idx = torch.topk(assign, topk, dim=-1)
        mask = torch.zeros_like(assign).scatter_(-1, topk_idx, 1.0)
        sparse = assign * mask
        return sparse / sparse.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    @torch.no_grad()
    def update_mixture_pi(self, q: torch.Tensor) -> dict:
        if not (self.use_mixture_pi and self.use_dirichlet_pi):
            return self.pi_diagnostics(enabled=self.use_mixture_pi)
        count = q.detach().sum(dim=0)
        alpha = torch.as_tensor(
            self.dirichlet_alpha,
            device=count.device,
            dtype=count.dtype,
        )
        denom = (count.sum() + count.numel() * alpha).clamp(min=self.pi_eps)
        pi_new = (count + alpha) / denom
        if self.pi_update_momentum > 0.0:
            old_pi = self.prototype_pi.to(device=pi_new.device, dtype=pi_new.dtype)
            pi_new = self.pi_update_momentum * old_pi + (1.0 - self.pi_update_momentum) * pi_new
            pi_new = pi_new / pi_new.sum().clamp(min=self.pi_eps)
        self.prototype_pi.copy_(pi_new.to(device=self.prototype_pi.device, dtype=self.prototype_pi.dtype))
        return self.pi_diagnostics(enabled=True)

    @torch.no_grad()
    def pi_diagnostics(self, enabled: bool | None = None) -> dict:
        if enabled is None:
            enabled = self.use_mixture_pi
        if not enabled:
            nan = float("nan")
            return {
                "pi_entropy": nan,
                "pi_max": nan,
                "pi_min": nan,
                "pi_top5_mass": nan,
                "pi_top1": nan,
                "pi_top5_sum": nan,
                "pi_active_count": nan,
                "pi_effective_components": nan,
                "pi_kl_to_uniform": nan,
            }
        pi = self.prototype_pi.detach().clamp(min=self.pi_eps)
        pi = pi / pi.sum().clamp(min=self.pi_eps)
        entropy = -(pi * pi.log()).sum()
        topk = min(5, pi.numel())
        sorted_pi = pi.sort(descending=True).values
        threshold = (1.0 / pi.numel()) * 0.1
        log_uniform = math.log(1.0 / pi.numel())
        kl_to_uniform = (pi * (pi.log() - log_uniform)).sum()
        return {
            "pi_entropy": float(entropy.item()),
            "pi_max": float(pi.max().item()),
            "pi_min": float(pi.min().item()),
            "pi_top5_mass": float(sorted_pi[:topk].sum().item()),
            "pi_top1": float(sorted_pi[0].item()),
            "pi_top5_sum": float(sorted_pi[:topk].sum().item()),
            "pi_active_count": int((pi > threshold).sum().item()),
            "pi_effective_components": float(entropy.exp().item()),
            "pi_kl_to_uniform": float(kl_to_uniform.item()),
        }

    def forward(
        self,
        h: torch.Tensor,
        training: bool,
        allow_h_init: bool = True,
    ) -> dict:
        if allow_h_init:
            self.proto_bank.ensure_initialized(h)
        p = self.proto_bank()
        assign = self.compute_assignment(h, p)

        if self.assign_dropout > 0.0:
            before_dropout = assign
            assign = F.dropout(assign, p=self.assign_dropout, training=training)
            row_sum = assign.sum(dim=-1, keepdim=True)
            assign = torch.where(
                row_sum > 0,
                assign / row_sum.clamp(min=1e-8),
                before_dropout,
            )

        assign_sparse = self._topk_assign(assign)
        em_detach = bool(
            getattr(self, "em_mode", False)
            and getattr(self, "em_detach_q_in_m_step", False)
        )
        assign_m_step = assign.detach() if em_detach else assign
        assign_sparse_m_step = (
            assign_sparse.detach()
            if em_detach and assign_sparse is not None
            else assign_sparse
        )
        q = assign_sparse_m_step if assign_sparse_m_step is not None else assign_m_step

        if self.ema_context_source == "bank" or self.measure_apply_mode in (
            "context_only",
            "route_and_context",
        ):
            proto_context = self.context_prototypes(p)
            global_emb = q @ proto_context
        else:
            agg = self.aggregator(h, q)
            proto_context = agg["proto_context"]
            global_emb = agg["global_emb"]

        return {
            "assign": assign,
            "assign_sparse": assign_sparse,
            "assign_m_step": assign_m_step,
            "assign_sparse_m_step": assign_sparse_m_step,
            "global_emb": global_emb,
            "proto_context": proto_context,
            "proto": p,
            "prototype_pi": self.prototype_pi,
        }


class _RouterGateFusion(nn.Module):
    """Use a prototype posterior q to gate a hidden representation."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.router_gate_type not in (
            "router_gate",
            "router_residual_gate",
            "router_scale_gate",
            "router_hadamard_gate",
        ):
            raise ValueError(
                "router_gate_type must be router_gate | router_residual_gate | router_scale_gate | router_hadamard_gate"
            )
        self.gate_type = cfg.router_gate_type
        self.proj = nn.Linear(cfg.num_prototypes, cfg.hidden_dim)
        gamma_value = (
            float(cfg.router_gate_init_gamma)
            if cfg.router_gate_learnable_gamma
            else float(getattr(cfg, "router_gate_fixed_gamma", cfg.router_gate_gamma))
        )
        gamma = torch.tensor(gamma_value, dtype=torch.float32)
        if cfg.router_gate_learnable_gamma:
            self.gamma = nn.Parameter(gamma)
        else:
            self.register_buffer("gamma", gamma)

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.proj(q)
        if self.gate_type == "router_gate":
            gate = torch.sigmoid(raw)
            return gate * h, gate
        if self.gate_type == "router_residual_gate":
            gate = torch.sigmoid(raw)
            return h + self.gamma * (gate * h), gate
        scale = torch.tanh(raw)
        gate = 1.0 + self.gamma * scale
        return h * gate, gate

    def gamma_value(self) -> float:
        return float(self.gamma.detach().item())


class _HadamardGateFusion(nn.Module):
    """Multiplicative Hadamard gate from q or context into hidden space."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        learnable_gamma: bool = True,
        init_gamma: float = 0.0,
        fixed_gamma: float = 0.1,
    ):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        gamma = torch.tensor(
            float(init_gamma if learnable_gamma else fixed_gamma),
            dtype=torch.float32,
        )
        if learnable_gamma:
            self.gamma = nn.Parameter(gamma)
        else:
            self.register_buffer("gamma", gamma)

    def forward(self, h: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = torch.tanh(self.proj(source))
        gate = 1.0 + self.gamma * scale
        return h * gate, gate

    def gamma_value(self) -> float:
        return float(self.gamma.detach().item())


class FullModel(nn.Module):
    """Backbone-only model with an optional prototype routing branch."""

    def __init__(self, cfg: ModelConfig, backbone: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone
        self.current_epoch = 0
        d = cfg.hidden_dim

        self.use_proto = cfg.use_prototype_router
        if self.use_proto:
            if cfg.num_routing_layers < 1:
                raise ValueError(
                    "num_routing_layers must be >= 1 when prototype routing is enabled"
                )
            self.proto_bank = PrototypeBank(
                cfg.num_prototypes,
                d,
                proto_update=cfg.proto_update,
                ema_beta=cfg.ema_beta,
                ema_normalize_proto=cfg.ema_normalize_proto,
                ema_detach=cfg.ema_detach,
                ema_init=cfg.ema_init,
                ema_min_count=cfg.ema_min_count,
                ema_reinit_dead=cfg.ema_reinit_dead,
                ema_dead_threshold=cfg.ema_dead_threshold,
                ema_reinit_patience=cfg.ema_reinit_patience,
                proto_init_mode=cfg.proto_init_mode,
                proto_init_gain=cfg.proto_init_gain,
                use_proto_orthogonal_constraint=cfg.use_proto_orthogonal_constraint,
                proto_orth_constraint_type=cfg.proto_orth_constraint_type,
                proto_orth_lambda=cfg.proto_orth_lambda,
                proto_orth_every=cfg.proto_orth_every,
                proto_orth_normalize=cfg.proto_orth_normalize,
                proto_orth_target_norm=cfg.proto_orth_target_norm,
                seed=cfg.seed,
            )
            self.routing_layers = nn.ModuleList(
                [_RoutingLayer(cfg, self.proto_bank) for _ in range(cfg.num_routing_layers)]
            )
            for routing_layer in self.routing_layers:
                routing_layer.em_mode = bool(cfg.em_mode)
                routing_layer.em_detach_q_in_m_step = bool(cfg.em_detach_q_in_m_step)
            self.use_router_gate = bool(
                cfg.use_router_gate_fusion and cfg.router_gate_stage != "none"
            )
            if self.use_router_gate:
                if cfg.router_gate_stage not in ("pre", "post", "current"):
                    raise ValueError("router_gate_stage must be none | pre | post | current")
                self.router_gate = _RouterGateFusion(cfg)
            self.use_pre_encode = bool(
                cfg.use_proto_pre_encode
                or cfg.proto_stage_mode in ("encode_decode", "encode_only")
            )
            self.use_post_decode = bool(
                cfg.use_proto_post_decode
                or cfg.proto_stage_mode in ("post_decode", "encode_decode")
            )
            if self.use_pre_encode or (
                getattr(self, "use_router_gate", False) and cfg.router_gate_stage == "pre"
            ):
                self.pre_input_proj = nn.Linear(cfg.in_channels, d)
                self.pre_to_input = (
                    nn.Identity() if cfg.in_channels == d else nn.Linear(d, cfg.in_channels)
                )
            if self.use_pre_encode and cfg.pre_encode_fusion == "router_hadamard_gate":
                self.pre_hadamard_gate = _HadamardGateFusion(
                    cfg.num_prototypes,
                    d,
                    learnable_gamma=cfg.pre_encode_gate_learnable_gamma,
                    init_gamma=cfg.pre_encode_gate_init_gamma,
                    fixed_gamma=cfg.router_gate_fixed_gamma,
                )
            if self.use_pre_encode and cfg.pre_encode_fusion != "router_hadamard_gate":
                self.pre_fusion = self._make_stage_fusion(
                    cfg.pre_encode_fusion,
                    cfg.pre_encode_gamma,
                    d,
                )
            if self.use_post_decode:
                if cfg.post_decode_fusion in (
                    "router_hadamard_decode",
                    "context_hadamard_decode",
                ):
                    gate_input_dim = (
                        cfg.num_prototypes
                        if cfg.post_decode_fusion == "router_hadamard_decode"
                        else d
                    )
                    self.post_hadamard_gate = _HadamardGateFusion(
                        gate_input_dim,
                        d,
                        learnable_gamma=cfg.post_decode_gate_learnable_gamma,
                        init_gamma=cfg.post_decode_gate_init_gamma,
                        fixed_gamma=cfg.router_gate_fixed_gamma,
                    )
                else:
                    self.post_fusion = self._make_stage_fusion(
                        cfg.post_decode_fusion,
                        cfg.post_decode_gamma,
                        d,
                    )
            self.fusion = FusionModule(
                d,
                cfg.fusion_type,
                residual_gamma=cfg.residual_gamma,
            )

        self.classifier = NodeClassifier(d, cfg.out_channels)

    def _make_stage_fusion(self, fusion_type: str, gamma: float, hidden_dim: int):
        if fusion_type == "context_only":
            return None
        residual_gamma = gamma if fusion_type == "residual" else None
        return FusionModule(hidden_dim, fusion_type, residual_gamma=residual_gamma)

    def _apply_stage_fusion(self, h: torch.Tensor, context: torch.Tensor, fusion_type: str, module):
        if fusion_type == "context_only":
            return context
        return module(h, context)

    def _data_with_x(self, data, x: torch.Tensor):
        new_data = copy.copy(data)
        new_data.x = x
        return new_data

    def _routing_stage(self, h: torch.Tensor, stage: str, use_detached_q: bool) -> dict:
        layer = self.routing_layers[-1]
        layer_out = layer(h, self.training, allow_h_init=self._prototype_injection_enabled())
        q_dense = layer_out["assign"]
        q_sparse = layer_out["assign_sparse"]
        q_m = q_sparse if q_sparse is not None else q_dense
        if use_detached_q:
            q_m = q_m.detach()
        proto_context = layer.context_prototypes(layer_out["proto"])
        context = q_m @ proto_context
        return {
            f"assign_{stage}": q_dense,
            f"assign_sparse_{stage}": q_sparse,
            f"assign_{stage}_m_step": q_dense.detach() if use_detached_q else q_dense,
            f"assign_sparse_{stage}_m_step": (
                q_sparse.detach() if use_detached_q and q_sparse is not None else q_sparse
            ),
            f"context_{stage}": context,
            f"proto_{stage}": layer_out["proto"],
        }

    def _router_gate_q_from_stage(self, stage_out: dict, stage: str) -> torch.Tensor:
        sparse_key = f"assign_sparse_{stage}_m_step" if self.cfg.router_gate_detach_q else f"assign_sparse_{stage}"
        dense_key = f"assign_{stage}_m_step" if self.cfg.router_gate_detach_q else f"assign_{stage}"
        if self.cfg.router_gate_use_sparse_q:
            q = stage_out.get(sparse_key)
            if q is not None:
                return q.detach() if self.cfg.router_gate_detach_q else q
        q = stage_out.get(dense_key)
        if q is None:
            raise RuntimeError(f"missing assignment for router gate stage={stage}")
        return q.detach() if self.cfg.router_gate_detach_q else q

    def _apply_router_gate(self, h: torch.Tensor, stage_out: dict, stage: str) -> tuple[torch.Tensor, dict]:
        q = self._router_gate_q_from_stage(stage_out, stage)
        gated, gate_value = self.router_gate(h, q)
        return gated, {
            "router_gate_stage": stage,
            "router_gate_q": q,
            "router_gate_value": gate_value,
            "router_gate_output": gated,
            "router_gate_final_gamma": self.router_gate.gamma_value(),
        }

    @staticmethod
    def _gate_stats(prefix: str, gate: torch.Tensor, gamma: float) -> dict:
        detached = gate.detach()
        return {
            f"{prefix}_gate_value": gate,
            f"{prefix}_gate_mean": float(detached.mean().item()),
            f"{prefix}_gate_std": float(detached.std(unbiased=True).item())
            if detached.numel() > 1
            else 0.0,
            f"{prefix}_gate_min": float(detached.min().item()),
            f"{prefix}_gate_max": float(detached.max().item()),
            f"{prefix}_gate_gamma_final": float(gamma),
        }

    def _stage_q_for_gate(
        self,
        stage_out: dict,
        stage: str,
        use_sparse: bool,
        detach: bool,
    ) -> torch.Tensor:
        if use_sparse:
            q = stage_out.get(f"assign_sparse_{stage}_m_step" if detach else f"assign_sparse_{stage}")
            if q is not None:
                return q.detach() if detach else q
        q = stage_out.get(f"assign_{stage}_m_step" if detach else f"assign_{stage}")
        if q is None:
            raise RuntimeError(f"missing assignment for {stage} Hadamard gate")
        return q.detach() if detach else q

    def _apply_pre_hadamard_gate(self, h: torch.Tensor, pre_out: dict) -> tuple[torch.Tensor, dict]:
        q = self._stage_q_for_gate(
            pre_out,
            "pre",
            use_sparse=self.cfg.pre_encode_gate_use_sparse_q,
            detach=self.cfg.pre_encode_use_detached_q,
        )
        gated, gate = self.pre_hadamard_gate(h, q)
        return gated, self._gate_stats("pre", gate, self.pre_hadamard_gate.gamma_value())

    def _apply_post_hadamard_gate(self, h: torch.Tensor, post_out: dict) -> tuple[torch.Tensor, dict]:
        if self.cfg.post_decode_fusion == "router_hadamard_decode":
            source = self._stage_q_for_gate(
                post_out,
                "post",
                use_sparse=self.cfg.post_decode_gate_use_sparse_q,
                detach=self.cfg.post_decode_use_detached_q,
            )
        else:
            source_q = self._stage_q_for_gate(
                post_out,
                "post",
                use_sparse=self.cfg.post_decode_gate_use_sparse_q,
                detach=self.cfg.post_decode_use_detached_q,
            )
            source = source_q @ post_out["proto_post"]
        gated, gate = self.post_hadamard_gate(h, source)
        return gated, self._gate_stats("post", gate, self.post_hadamard_gate.gamma_value())

    def set_active_proto_mask(self, mask: torch.Tensor | None) -> None:
        if not self.use_proto:
            raise RuntimeError("active prototype masks require use_prototype_router=true")
        for routing_layer in self.routing_layers:
            routing_layer.set_active_proto_mask(mask)

    def clear_active_proto_mask(self) -> None:
        if self.use_proto:
            for routing_layer in self.routing_layers:
                routing_layer.clear_active_proto_mask()

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def _prototype_injection_enabled(self) -> bool:
        if not self.use_proto:
            return False
        if self.cfg.proto_update == "ema" and self.current_epoch < self.cfg.ema_warmup_epochs:
            return False
        return True

    def forward(self, data) -> dict:
        pre_out = None
        if self.use_proto and (
            getattr(self, "use_pre_encode", False)
            or (
                getattr(self, "use_router_gate", False)
                and self.cfg.router_gate_stage == "pre"
            )
        ):
            h0 = F.relu(self.pre_input_proj(data.x))
            pre_out = self._routing_stage(
                h0,
                "pre",
                use_detached_q=self.cfg.pre_encode_use_detached_q,
            )
            if self.cfg.pre_encode_fusion == "router_hadamard_gate":
                h_pre_encoded, gate_out = self._apply_pre_hadamard_gate(h0, pre_out)
                pre_out.update(gate_out)
            elif getattr(self, "use_router_gate", False) and self.cfg.router_gate_stage == "pre":
                h_pre_encoded, gate_out = self._apply_router_gate(h0, pre_out, "pre")
                pre_out.update(gate_out)
            else:
                h_pre_encoded = self._apply_stage_fusion(
                    h0,
                    pre_out["context_pre"],
                    self.cfg.pre_encode_fusion,
                    self.pre_fusion,
                )
            bb_data = self._data_with_x(data, self.pre_to_input(h_pre_encoded))
        else:
            h_pre_encoded = None
            bb_data = data

        bb_out = self.backbone(bb_data)
        local_emb = bb_out["node_emb"]

        out = {
            "logits": None,
            "node_emb": local_emb,
            "local_emb": local_emb,
            "global_emb": None,
            "assign": None,
            "assign_sparse": None,
            "assign_m_step": None,
            "assign_sparse_m_step": None,
            "proto": None,
            "proto_context": None,
            "prototype_diagnostics": {},
            "backbone_aux": bb_out.get("aux"),
            "classifier_aux": None,
            "context_pre": None,
            "h_pre_encoded": h_pre_encoded,
            "context_post": None,
            "h_post_decoded": None,
            "router_gate_stage": "none",
            "router_gate_q": None,
            "router_gate_value": None,
            "router_gate_output": None,
            "router_gate_final_gamma": float("nan"),
            "pre_gate_value": None,
            "pre_gate_mean": float("nan"),
            "pre_gate_std": float("nan"),
            "pre_gate_min": float("nan"),
            "pre_gate_max": float("nan"),
            "pre_gate_gamma_final": float("nan"),
            "post_gate_value": None,
            "post_gate_mean": float("nan"),
            "post_gate_std": float("nan"),
            "post_gate_min": float("nan"),
            "post_gate_max": float("nan"),
            "post_gate_gamma_final": float("nan"),
            "e_step_kl_value": 0.0,
            "proto_orth_reg_value": 0.0,
        }

        if pre_out is not None:
            out.update(pre_out)

        if self.use_proto:
            if getattr(self, "use_post_decode", False) or (
                getattr(self, "use_router_gate", False)
                and self.cfg.router_gate_stage == "post"
            ):
                post_out = self._routing_stage(
                    local_emb,
                    "post",
                    use_detached_q=self.cfg.post_decode_use_detached_q,
                )
                if self.cfg.post_decode_fusion in (
                    "router_hadamard_decode",
                    "context_hadamard_decode",
                ):
                    h_post_decoded, gate_out = self._apply_post_hadamard_gate(
                        local_emb,
                        post_out,
                    )
                    post_out.update(gate_out)
                elif getattr(self, "use_router_gate", False) and self.cfg.router_gate_stage == "post":
                    h_post_decoded, gate_out = self._apply_router_gate(local_emb, post_out, "post")
                    post_out.update(gate_out)
                else:
                    h_post_decoded = self._apply_stage_fusion(
                        local_emb,
                        post_out["context_post"],
                        self.cfg.post_decode_fusion,
                        self.post_fusion,
                    )
                node_emb = h_post_decoded if self._prototype_injection_enabled() else local_emb
                out.update(post_out)
                out.update(
                    {
                        "node_emb": node_emb,
                        "global_emb": post_out["context_post"],
                        "assign": post_out["assign_post"],
                        "assign_sparse": post_out["assign_sparse_post"],
                        "assign_m_step": post_out["assign_post_m_step"],
                        "assign_sparse_m_step": post_out["assign_sparse_post_m_step"],
                        "proto": post_out["proto_post"],
                        "proto_context": post_out["context_post"],
                        "h_post_decoded": h_post_decoded,
                        "prototype_pi": self.routing_layers[-1].prototype_pi,
                    }
                )
            elif self.cfg.proto_stage_mode == "encode_only":
                node_emb = local_emb
                if pre_out is not None:
                    out.update(
                        {
                            "node_emb": node_emb,
                            "global_emb": pre_out["context_pre"],
                            "assign": pre_out["assign_pre"],
                            "assign_sparse": pre_out["assign_sparse_pre"],
                            "assign_m_step": pre_out["assign_pre_m_step"],
                            "assign_sparse_m_step": pre_out["assign_sparse_pre_m_step"],
                            "proto": pre_out["proto_pre"],
                            "proto_context": pre_out["context_pre"],
                            "prototype_pi": self.routing_layers[-1].prototype_pi,
                        }
                    )
            else:
                h = local_emb
                layer_out = None
                allow_h_init = self._prototype_injection_enabled()
                for routing_layer in self.routing_layers:
                    layer_out = routing_layer(h, self.training, allow_h_init=allow_h_init)
                    h = layer_out["global_emb"]

                global_emb = layer_out["global_emb"]
                if (
                    getattr(self, "use_router_gate", False)
                    and self.cfg.router_gate_stage == "current"
                    and self._prototype_injection_enabled()
                ):
                    current_stage = {
                        "assign_current": layer_out["assign"],
                        "assign_sparse_current": layer_out["assign_sparse"],
                        "assign_current_m_step": layer_out["assign_m_step"],
                        "assign_sparse_current_m_step": layer_out["assign_sparse_m_step"],
                    }
                    node_emb, gate_out = self._apply_router_gate(
                        local_emb,
                        current_stage,
                        "current",
                    )
                    out.update(gate_out)
                else:
                    node_emb = (
                        self.fusion(local_emb, global_emb)
                        if self._prototype_injection_enabled()
                        else local_emb
                    )
                out.update(
                    {
                        "node_emb": node_emb,
                        "global_emb": global_emb,
                        "assign": layer_out["assign"],
                        "assign_sparse": layer_out["assign_sparse"],
                        "assign_m_step": layer_out["assign_m_step"],
                        "assign_sparse_m_step": layer_out["assign_sparse_m_step"],
                        "proto": layer_out["proto"],
                        "proto_context": layer_out["proto_context"],
                        "prototype_pi": layer_out.get("prototype_pi"),
                    }
                )
            aux = self.compute_em_auxiliary_losses(out)
            out["e_step_kl_value"] = aux["e_step_kl_value"]
            out["proto_orth_reg_value"] = aux["proto_orth_reg_value"]
            out["prototype_diagnostics"] = self.prototype_diagnostics(out)
        else:
            node_emb = local_emb

        out["logits"] = self.classifier(node_emb)
        return out

    def _q_for_stage(self, out: dict, stage: str, sparse: bool = True):
        if stage == "current":
            if sparse:
                q = out.get("assign_sparse_m_step")
                if q is not None:
                    return q
                q = out.get("assign_sparse")
                if q is not None:
                    return q
            return out.get("assign_m_step") if out.get("assign_m_step") is not None else out.get("assign")
        key = f"assign_sparse_{stage}_m_step" if sparse else f"assign_{stage}_m_step"
        q = out.get(key)
        if q is None and sparse:
            q = out.get(f"assign_{stage}_m_step")
        return q

    def _stage_list(self, stage: str) -> list[str]:
        if stage == "both":
            return ["pre", "post"]
        return [stage]

    def _available_stage_q(self, out: dict, stage: str, sparse: bool = True):
        stages = self._stage_list(stage)
        qs = []
        for item in stages:
            q = self._q_for_stage(out, item, sparse=sparse)
            if q is not None:
                qs.append(q)
        if not qs:
            return None
        if len(qs) == 1:
            return qs[0]
        return torch.stack(qs, dim=0).mean(dim=0)

    def compute_em_auxiliary_losses(self, out: dict) -> dict:
        zero = out["node_emb"].new_zeros(())
        kl_loss = zero
        if self.use_proto and self.cfg.use_e_step_kl_loss and self.cfg.e_step_kl_lambda > 0.0:
            for stage in self._stage_list(self.cfg.e_step_kl_stage):
                q = self._q_for_stage(out, stage, sparse=self.cfg.e_step_kl_use_sparse_q)
                if q is None:
                    continue
                pi = self.routing_layers[-1].prototype_pi.to(device=q.device, dtype=q.dtype)
                if self.cfg.e_step_kl_detach_pi:
                    pi = pi.detach()
                pi = pi / pi.sum().clamp(min=self.cfg.pi_eps)
                q_safe = q.clamp(min=self.cfg.pi_eps)
                pi_safe = pi.clamp(min=self.cfg.pi_eps)
                if self.cfg.e_step_kl_objective == "forward":
                    kl = (q_safe * (q_safe.log() - pi_safe.log())).sum(dim=-1).mean()
                else:
                    kl = (pi_safe.unsqueeze(0) * (pi_safe.log().unsqueeze(0) - q_safe.log())).sum(dim=-1).mean()
                kl_loss = kl_loss + kl
        orth_loss = zero
        if self.use_proto and self.cfg.use_proto_orthogonal_regularizer and self.cfg.proto_orth_reg_lambda > 0.0:
            proto = F.normalize(self.proto_bank(), p=2, dim=-1)
            gram = proto @ proto.T
            eye = torch.eye(gram.size(0), dtype=torch.bool, device=gram.device)
            offdiag = gram[~eye]
            orth_loss = (offdiag * offdiag).mean() if offdiag.numel() else zero
        weighted = self.cfg.e_step_kl_lambda * kl_loss + self.cfg.proto_orth_reg_lambda * orth_loss
        return {
            "weighted_loss": weighted,
            "e_step_kl_value": float(kl_loss.detach().item()),
            "proto_orth_reg_value": float(orth_loss.detach().item()),
        }

    def compute_usage_balance_loss(self, out: dict) -> dict:
        zero = out["logits"].new_zeros(())
        if not self.use_proto:
            nan = float("nan")
            return {
                "loss": zero,
                "weighted_loss": zero,
                "usage_entropy": nan,
                "usage_eff_components": nan,
                "usage_top1": nan,
                "usage_top5_sum": nan,
            }
        source = self.cfg.usage_balance_source
        if source not in ("dense", "sparse"):
            raise ValueError("usage_balance_source must be dense | sparse")
        q = out.get("assign")
        if self.cfg.em_mode and self.cfg.em_detach_q_in_m_step:
            q = out.get("assign_m_step", q)
            if source == "sparse" and out.get("assign_sparse_m_step") is not None:
                q = out["assign_sparse_m_step"]
        elif source == "sparse" and out.get("assign_sparse") is not None:
            q = out["assign_sparse"]
        if q is None:
            nan = float("nan")
            return {
                "loss": zero,
                "weighted_loss": zero,
                "usage_entropy": nan,
                "usage_eff_components": nan,
                "usage_top1": nan,
                "usage_top5_sum": nan,
            }
        usage_diag = q.detach().mean(dim=0)
        usage_diag = usage_diag / usage_diag.sum().clamp(min=self.cfg.usage_balance_eps)
        entropy = -(
            usage_diag.clamp(min=self.cfg.usage_balance_eps)
            * usage_diag.clamp(min=self.cfg.usage_balance_eps).log()
        ).sum()
        sorted_usage = usage_diag.sort(descending=True).values
        if self.cfg.use_usage_balance_loss:
            q_for_loss = q.detach() if self.cfg.usage_balance_detach else q
            usage = q_for_loss.mean(dim=0)
            loss = q_for_loss.size(-1) * (usage * usage).sum()
        else:
            loss = zero
        return {
            "loss": loss,
            "weighted_loss": float(self.cfg.usage_balance_lambda) * loss,
            "usage_entropy": float(entropy.item()),
            "usage_eff_components": float(entropy.exp().item()),
            "usage_top1": float(sorted_usage[0].item()),
            "usage_top5_sum": float(sorted_usage[: min(5, sorted_usage.numel())].sum().item()),
        }

    @torch.no_grad()
    def update_prototypes_from_output(self, out: dict, epoch: int | None = None) -> dict:
        stats = {"ema_update_delta": 0.0, "dead_proto_count": 0}
        if not self.use_proto:
            return stats
        if epoch is not None:
            self.set_epoch(epoch)

        if (
            self.cfg.use_mixture_pi
            and self.cfg.use_dirichlet_pi
            and out.get("assign") is not None
        ):
            layer = self.routing_layers[-1]
            if self.current_epoch >= self.cfg.pi_warmup_epochs and (
                self.current_epoch % self.cfg.pi_update_interval == 0
            ):
                if self.cfg.pi_update_source not in ("dense", "sparse"):
                    raise ValueError("pi_update_source must be dense | sparse")
                q_pi = self._available_stage_q(
                    out,
                    self.cfg.pi_update_stage,
                    sparse=self.cfg.pi_update_source == "sparse",
                )
                if q_pi is None:
                    q_pi = self._available_stage_q(
                        out,
                        "current",
                        sparse=self.cfg.pi_update_source == "sparse",
                    )
                stats.update(layer.update_mixture_pi(q_pi))
            else:
                stats.update(layer.pi_diagnostics(enabled=True))

        if self.cfg.proto_update != "ema":
            return stats
        if self.current_epoch < self.cfg.ema_warmup_epochs:
            return stats
        if self.cfg.ema_update_freq <= 0:
            return stats
        if self.current_epoch % self.cfg.ema_update_freq != 0:
            return stats

        q = self._available_stage_q(out, self.cfg.ema_update_stage, sparse=True)
        if q is None:
            q = self._available_stage_q(out, "current", sparse=True)
        stats.update(self.proto_bank.update_ema(out["local_emb"].detach(), q.detach() if q is not None else q))
        return stats

    @torch.no_grad()
    def prototype_diagnostics(self, out: dict, ema_stats: dict | None = None) -> dict:
        if not self.use_proto or out.get("assign") is None:
            return {}

        if self.cfg.em_mode and self.cfg.em_detach_q_in_m_step:
            q = out.get("assign_sparse_m_step")
            if q is None:
                q = out.get("assign_m_step")
        else:
            q = out["assign_sparse"] if out.get("assign_sparse") is not None else out["assign"]
        usage = q.sum(dim=0)
        usage = usage / usage.sum().clamp(min=1e-8)
        sorted_usage = usage.sort(descending=True).values
        usage_entropy = -(
            usage.clamp(min=1e-12) * usage.clamp(min=1e-12).log()
        ).sum()
        active_mask = usage > 1e-4

        proto = self.proto_bank().detach()
        proto_norm = proto.norm(dim=-1)
        proto_unit = F.normalize(proto, p=2, dim=-1)
        cosine = proto_unit @ proto_unit.T
        if cosine.size(0) > 1:
            mask = ~torch.eye(cosine.size(0), dtype=torch.bool, device=cosine.device)
            offdiag = cosine[mask]
            cosine_mean = offdiag.mean()
            cosine_max = offdiag.max()
            per_proto = cosine.masked_fill(
                torch.eye(cosine.size(0), dtype=torch.bool, device=cosine.device),
                float("-inf"),
            )
            topk_count = min(5, cosine.size(0) - 1)
            cosine_top5_max_mean = per_proto.topk(topk_count, dim=-1).values.mean()
        else:
            cosine_mean = torch.tensor(0.0, device=proto.device)
            cosine_max = torch.tensor(0.0, device=proto.device)
            cosine_top5_max_mean = torch.tensor(0.0, device=proto.device)

        dense = out["assign"].clamp(min=1e-12)
        entropy_dense = -(dense * dense.log()).sum(dim=-1).mean()
        sparse_source = out["assign_sparse"] if out.get("assign_sparse") is not None else out["assign"]
        sparse = sparse_source.clamp(min=1e-12)
        entropy_sparse = -(sparse * sparse.log()).sum(dim=-1).mean()

        h = out["local_emb"].detach()
        context = out["global_emb"].detach()
        h_norm = h.norm(dim=-1).mean().clamp(min=1e-8)
        context_norm_ratio = context.norm(dim=-1).mean() / h_norm

        gamma = 1.0
        if self.cfg.fusion_type == "residual":
            gamma_value = getattr(self.fusion, "gamma", torch.tensor(1.0, device=h.device))
            gamma = float(gamma_value.detach().abs().item())
        injected_context_norm_ratio = gamma * context_norm_ratio
        context_backbone_cosine = F.cosine_similarity(h, context, dim=-1).mean()
        ema_stats = ema_stats or {}
        pi_stats = self.routing_layers[-1].pi_diagnostics(
            enabled=self.cfg.use_mixture_pi
        )
        measure_error = self.routing_layers[-1].measure_orthogonal_error.detach()

        return {
            "active_proto_count": int(active_mask.sum().item()),
            "active_ratio": float(active_mask.float().mean().item()),
            "inactive_proto_count": int((~active_mask).sum().item()),
            "compression_ratio": float(active_mask.float().mean().item()),
            "effective_dictionary_size": float(usage_entropy.exp().item()),
            "usage_entropy": float(usage_entropy.item()),
            "usage_eff_components": float(usage_entropy.exp().item()),
            "usage_top1": float(sorted_usage[0].item()),
            "usage_top5_sum": float(sorted_usage[: min(5, sorted_usage.numel())].sum().item()),
            "usage_top10_sum": float(sorted_usage[: min(10, sorted_usage.numel())].sum().item()),
            "proto_usage_top1": float(sorted_usage[0].item()),
            "proto_usage_top5_sum": float(sorted_usage[: min(5, sorted_usage.numel())].sum().item()),
            "proto_usage_top10_sum": float(sorted_usage[: min(10, sorted_usage.numel())].sum().item()),
            "proto_usage_min": float(usage.min().item()),
            "proto_usage_max": float(usage.max().item()),
            "proto_usage_mean": float(usage.mean().item()),
            "proto_usage_std": float(usage.std(unbiased=True).item())
            if usage.numel() > 1
            else 0.0,
            "assignment_entropy_mean": float(entropy_dense.item()),
            "assignment_entropy_dense": float(entropy_dense.item()),
            "assignment_entropy_sparse": float(entropy_sparse.item()),
            "prototype_cosine_mean": float(cosine_mean.item()),
            "prototype_cosine_max_offdiag": float(cosine_max.item()),
            "prototype_cosine_top5_max_mean": float(cosine_top5_max_mean.item()),
            "prototype_norm_mean": float(proto_norm.mean().item()),
            "prototype_norm_std": float(proto_norm.std(unbiased=True).item())
            if proto_norm.numel() > 1
            else 0.0,
            "context_norm_ratio": float(context_norm_ratio.item()),
            "injected_context_norm_ratio": float(injected_context_norm_ratio.item()),
            "context_backbone_cosine": float(context_backbone_cosine.item()),
            "ema_update_delta": float(ema_stats.get("ema_update_delta", 0.0)),
            "dead_proto_count": int(
                ema_stats.get("dead_proto_count", int((usage < 1e-4).sum().item()))
            ),
            "measure_orthogonal_error": float(measure_error.item())
            if self.cfg.use_measure_space
            else float("nan"),
            **pi_stats,
        }
