"""Configuration objects for CMMP experiments."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    in_channels: int = 0
    out_channels: int = 0

    backbone_type: str = "tuned_gcn"  # tuned_gcn | gcnii_plain
    num_layers: int = 2
    hidden_dim: int = 64
    dropout: float = 0.5

    # Plain GCNII controls. These belong only to the GCN2Conv baseline.
    gcnii_alpha: float = 0.1
    gcnii_theta: float = 0.5
    gcnii_shared_weights: bool = True

    # Prototype routing. This path consumes only backbone output H.
    use_prototype_router: bool = False
    num_prototypes: int = 64
    assign_type: str = "dot"  # dot | bilinear | linear_proj
    use_topk: bool = True
    topk_assign: int = 8
    assignment_tau: float = 1.0
    use_measure_space: bool = False
    measure_transform_type: str = "identity"  # identity | frozen_qr_orthogonal | frozen_hadamard_sign
    measure_apply_mode: str = "none"
    measure_seed: int = 0
    measure_orthogonal_eps: float = 1e-5
    aggr_mode: str = "mean"  # mean | sum
    fusion_type: str = "gate"
    residual_gamma: Optional[float] = None
    num_routing_layers: int = 1
    assign_dropout: float = 0.0
    proto_update: str = "grad"  # grad | ema
    ema_beta: float = 0.03
    ema_update_freq: int = 1
    ema_normalize_proto: bool = True
    ema_detach: bool = True
    ema_init: str = "random"  # random | sample_h | farthest_h | kmeans_h
    ema_reinit_dead: bool = False
    ema_dead_threshold: float = 1e-4
    ema_reinit_patience: int = 20
    ema_warmup_epochs: int = 0
    ema_min_count: float = 1e-8
    ema_context_source: str = "mu"  # mu | bank
    proto_init_mode: str = "default"  # default | gaussian_normalized | gaussian_scaled | qr_orthogonal
    proto_init_gain: float = 1.0
    use_proto_orthogonal_constraint: bool = False
    proto_orth_constraint_type: str = "none"  # none | soft_repulsion
    proto_orth_lambda: float = 0.0
    proto_orth_every: int = 1
    proto_orth_normalize: bool = True
    proto_orth_target_norm: float = -1.0
    use_proto_pre_encode: bool = False
    pre_encode_fusion: str = "residual"
    pre_encode_gamma: float = 1.0
    pre_encode_use_detached_q: bool = True
    pre_encode_share_router: bool = True
    pre_encode_gate_learnable_gamma: bool = True
    pre_encode_gate_init_gamma: float = 0.0
    pre_encode_gate_use_sparse_q: bool = True
    use_proto_post_decode: bool = False
    post_decode_fusion: str = "residual"
    post_decode_gamma: float = 1.0
    post_decode_use_detached_q: bool = True
    post_decode_share_router: bool = True
    post_decode_gate_learnable_gamma: bool = True
    post_decode_gate_init_gamma: float = 0.0
    post_decode_gate_use_sparse_q: bool = True
    proto_stage_mode: str = "current"
    ema_update_stage: str = "current"
    pi_update_stage: str = "current"
    use_e_step_kl_loss: bool = False
    e_step_kl_lambda: float = 0.0
    e_step_kl_stage: str = "current"
    e_step_kl_use_sparse_q: bool = False
    e_step_kl_detach_pi: bool = True
    e_step_kl_objective: str = "forward"
    use_proto_orthogonal_regularizer: bool = False
    proto_orth_reg_lambda: float = 0.0
    proto_orth_reg_target: str = "offdiag"
    use_router_gate_fusion: bool = False
    router_gate_stage: str = "none"
    router_gate_type: str = "router_scale_gate"
    router_gate_use_sparse_q: bool = True
    router_gate_detach_q: bool = True
    router_gate_gamma: float = 0.1
    router_gate_fixed_gamma: float = 0.1
    router_gate_learnable_gamma: bool = True
    router_gate_init_gamma: float = 0.0
    use_mixture_pi: bool = False
    use_dirichlet_pi: bool = False
    lambda_pi: float = 0.0
    dirichlet_alpha: float = 1.0
    pi_update_source: str = "dense"  # dense | sparse
    pi_update_momentum: float = 0.99
    pi_warmup_epochs: int = 50
    pi_update_interval: int = 1
    pi_eps: float = 1e-12
    log_pi_clamp_min: float = -20.0
    log_pi_clamp_max: float = 0.0
    use_usage_balance_loss: bool = False
    usage_balance_lambda: float = 0.0
    usage_balance_source: str = "sparse"  # dense | sparse
    usage_balance_detach: bool = False
    usage_balance_eps: float = 1e-12
    em_mode: bool = False
    em_detach_q_in_m_step: bool = False
    em_force_proto_update_ema: bool = False
    seed: int = 123

    # Prototype auxiliary losses.
    use_balance_loss: bool = False
    use_entropy_loss: bool = False
    use_proto_sep: bool = False
    lambda_balance: float = 0.01
    lambda_entropy: float = 0.01
    lambda_sep: float = 0.001
    entropy_direction: str = "sparse"
    proto_sep_mode: str = "cosine"
    proto_sep_margin: float = 0.1


@dataclass
class TrainConfig:
    device: str = "cuda"
    lr: float = 0.01
    weight_decay: float = 5e-4
    num_epochs: int = 500
    patience: int = 500
    dataset: str = "cora"
    train_spilt: float = 20
    split_id: int = 1


def build_configs(args, data, labels=None) -> tuple[ModelConfig, TrainConfig]:
    """Build model and training configs from parsed CLI args."""
    in_ch = data.x.shape[1]
    label_source = labels if labels is not None else data.y
    out_ch = int(label_source.max().item()) + 1

    model_cfg = ModelConfig(
        in_channels=in_ch,
        out_channels=out_ch,
        backbone_type=args.backbone_type,
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        gcnii_alpha=args.gcnii_alpha,
        gcnii_theta=args.gcnii_theta,
        gcnii_shared_weights=args.gcnii_shared_weights,
        use_prototype_router=args.use_prototype_router,
        num_prototypes=args.num_prototypes,
        assign_type=args.assign_type,
        use_topk=args.use_topk,
        topk_assign=args.topk_assign,
        assignment_tau=args.assignment_tau,
        use_measure_space=args.use_measure_space,
        measure_transform_type=args.measure_transform_type,
        measure_apply_mode=args.measure_apply_mode,
        measure_seed=args.measure_seed,
        measure_orthogonal_eps=args.measure_orthogonal_eps,
        aggr_mode=args.aggr_mode,
        fusion_type=args.fusion_type,
        residual_gamma=args.residual_gamma,
        num_routing_layers=args.num_routing_layers,
        assign_dropout=args.assign_dropout,
        proto_update=args.proto_update,
        ema_beta=args.ema_beta,
        ema_update_freq=args.ema_update_freq,
        ema_normalize_proto=args.ema_normalize_proto,
        ema_detach=args.ema_detach,
        ema_init=args.ema_init,
        ema_reinit_dead=args.ema_reinit_dead,
        ema_dead_threshold=args.ema_dead_threshold,
        ema_reinit_patience=args.ema_reinit_patience,
        ema_warmup_epochs=args.ema_warmup_epochs,
        ema_min_count=args.ema_min_count,
        ema_context_source=args.ema_context_source,
        proto_init_mode=args.proto_init_mode,
        proto_init_gain=args.proto_init_gain,
        use_proto_orthogonal_constraint=args.use_proto_orthogonal_constraint,
        proto_orth_constraint_type=args.proto_orth_constraint_type,
        proto_orth_lambda=args.proto_orth_lambda,
        proto_orth_every=args.proto_orth_every,
        proto_orth_normalize=args.proto_orth_normalize,
        proto_orth_target_norm=args.proto_orth_target_norm,
        use_proto_pre_encode=args.use_proto_pre_encode,
        pre_encode_fusion=args.pre_encode_fusion,
        pre_encode_gamma=args.pre_encode_gamma,
        pre_encode_use_detached_q=args.pre_encode_use_detached_q,
        pre_encode_share_router=args.pre_encode_share_router,
        pre_encode_gate_learnable_gamma=args.pre_encode_gate_learnable_gamma,
        pre_encode_gate_init_gamma=args.pre_encode_gate_init_gamma,
        pre_encode_gate_use_sparse_q=args.pre_encode_gate_use_sparse_q,
        use_proto_post_decode=args.use_proto_post_decode,
        post_decode_fusion=args.post_decode_fusion,
        post_decode_gamma=args.post_decode_gamma,
        post_decode_use_detached_q=args.post_decode_use_detached_q,
        post_decode_share_router=args.post_decode_share_router,
        post_decode_gate_learnable_gamma=args.post_decode_gate_learnable_gamma,
        post_decode_gate_init_gamma=args.post_decode_gate_init_gamma,
        post_decode_gate_use_sparse_q=args.post_decode_gate_use_sparse_q,
        proto_stage_mode=args.proto_stage_mode,
        ema_update_stage=args.ema_update_stage,
        pi_update_stage=args.pi_update_stage,
        use_e_step_kl_loss=args.use_e_step_kl_loss,
        e_step_kl_lambda=args.e_step_kl_lambda,
        e_step_kl_stage=args.e_step_kl_stage,
        e_step_kl_use_sparse_q=args.e_step_kl_use_sparse_q,
        e_step_kl_detach_pi=args.e_step_kl_detach_pi,
        e_step_kl_objective=args.e_step_kl_objective,
        use_proto_orthogonal_regularizer=args.use_proto_orthogonal_regularizer,
        proto_orth_reg_lambda=args.proto_orth_reg_lambda,
        proto_orth_reg_target=args.proto_orth_reg_target,
        use_router_gate_fusion=args.use_router_gate_fusion,
        router_gate_stage=args.router_gate_stage,
        router_gate_type=args.router_gate_type,
        router_gate_use_sparse_q=args.router_gate_use_sparse_q,
        router_gate_detach_q=args.router_gate_detach_q,
        router_gate_gamma=args.router_gate_gamma,
        router_gate_fixed_gamma=args.router_gate_fixed_gamma,
        router_gate_learnable_gamma=args.router_gate_learnable_gamma,
        router_gate_init_gamma=args.router_gate_init_gamma,
        use_mixture_pi=args.use_mixture_pi,
        use_dirichlet_pi=args.use_dirichlet_pi,
        lambda_pi=args.lambda_pi,
        dirichlet_alpha=args.dirichlet_alpha,
        pi_update_source=args.pi_update_source,
        pi_update_momentum=args.pi_update_momentum,
        pi_warmup_epochs=args.pi_warmup_epochs,
        pi_update_interval=args.pi_update_interval,
        pi_eps=args.pi_eps,
        log_pi_clamp_min=args.log_pi_clamp_min,
        log_pi_clamp_max=args.log_pi_clamp_max,
        use_usage_balance_loss=args.use_usage_balance_loss,
        usage_balance_lambda=args.usage_balance_lambda,
        usage_balance_source=args.usage_balance_source,
        usage_balance_detach=args.usage_balance_detach,
        usage_balance_eps=args.usage_balance_eps,
        em_mode=args.em_mode,
        em_detach_q_in_m_step=args.em_detach_q_in_m_step,
        em_force_proto_update_ema=args.em_force_proto_update_ema,
        seed=args.seed,
        use_balance_loss=args.use_balance_loss,
        use_entropy_loss=args.use_entropy_loss,
        use_proto_sep=args.use_proto_sep,
        lambda_balance=args.lambda_balance,
        lambda_entropy=args.lambda_entropy,
        lambda_sep=args.lambda_sep,
        entropy_direction=args.entropy_direction,
        proto_sep_mode=args.proto_sep_mode,
        proto_sep_margin=args.proto_sep_margin,
    )

    train_cfg = TrainConfig(
        device=args.device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_epochs=args.num_epochs,
        patience=args.patience,
        dataset=args.dataset,
        train_spilt=args.train_spilt,
        split_id=args.split_id,
    )

    return model_cfg, train_cfg
