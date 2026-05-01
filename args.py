"""Command-line arguments for CMMP.

This module is safe to import from tests, notebooks, and external runners:
argument parsing only happens when parse_args() is called explicitly.
"""

import argparse
import warnings

def _bool(v):
    """argparse bool helper supporting true/false/1/0 strings."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "1", "yes"):
        return True
    if v.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )

    env = parser.add_argument_group("Environment")
    env.add_argument("--device", type=str, default="cuda")
    env.add_argument(
        "--dataset",
        type=str,
        default="cora",
        help="cora | citeseer | pubmed",
    )
    env.add_argument("--new_split", type=_bool, default=False)
    env.add_argument(
        "--train_spilt",
        type=float,
        default=20,
        help="training split setting, e.g. 20 / 0.48 / 0.6",
    )
    env.add_argument("--split_id", type=int, default=1)

    bb = parser.add_argument_group("Backbone")
    bb.add_argument(
        "--backbone_type",
        type=str,
        default="tuned_gcn",
        help="tuned_gcn | gcnii_plain",
    )
    bb.add_argument(
        "-bb",
        "--backbone",
        type=str,
        default=None,
        help="[deprecated] use --backbone_type",
    )
    bb.add_argument("--num_layers", type=int, default=8, help="number of layers")
    bb.add_argument(
        "--proir_layers",
        type=int,
        default=None,
        help="[deprecated] use --num_layers",
    )
    bb.add_argument("--hidden_dim", type=int, default=64, help="hidden dimension")
    bb.add_argument(
        "--p_hidden",
        type=int,
        default=None,
        help="[deprecated] use --hidden_dim",
    )
    bb.add_argument("--n", type=int, default=None, help="[deprecated] use --hidden_dim")
    bb.add_argument("--dropout", type=float, default=0.5)
    bb.add_argument(
        "--pdr",
        type=float,
        default=None,
        help="[deprecated] use --dropout",
    )
    bb.add_argument(
        "--gcnii_alpha",
        type=float,
        default=0.1,
        help="plain GCNII initial residual alpha",
    )
    bb.add_argument(
        "--gcnii_theta",
        type=float,
        default=0.5,
        help="plain GCNII identity mapping theta",
    )
    bb.add_argument(
        "--gcnii_shared_weights",
        type=_bool,
        default=True,
        help="plain GCNII shared weight matrix setting",
    )

    proto = parser.add_argument_group("Prototype Routing")
    proto.add_argument("--use_prototype_router", type=_bool, default=False)
    proto.add_argument("--num_prototypes", type=int, default=64)
    proto.add_argument(
        "--assign_type",
        type=str,
        default="dot",
        help="dot | bilinear | linear_proj",
    )
    proto.add_argument("--use_topk", type=_bool, default=True)
    proto.add_argument("--topk_assign", type=int, default=8)
    proto.add_argument(
        "--assignment_tau",
        type=float,
        default=1.0,
        help="assignment softmax temperature; 1.0 preserves the default behavior",
    )
    proto.add_argument("--use_measure_space", type=_bool, default=False)
    proto.add_argument(
        "--measure_transform_type",
        type=str,
        choices=("identity", "frozen_qr_orthogonal", "frozen_hadamard_sign"),
        default="identity",
    )
    proto.add_argument(
        "--measure_apply_mode",
        type=str,
        choices=("none", "route_only", "context_only", "route_and_context"),
        default="none",
    )
    proto.add_argument("--measure_seed", type=int, default=0)
    proto.add_argument("--measure_orthogonal_eps", type=float, default=1e-5)
    proto.add_argument("--aggr_mode", type=str, default="mean", help="mean | sum")
    proto.add_argument(
        "--fusion_type",
        type=str,
        default="gate",
        help="add | residual | concat_linear | concat_mlp | gate",
    )
    proto.add_argument(
        "--residual_gamma",
        type=float,
        default=None,
        help="residual fusion gamma; None means learnable",
    )
    proto.add_argument("--num_routing_layers", type=int, default=1)
    proto.add_argument("--assign_dropout", type=float, default=0.0)
    proto.add_argument(
        "--proto_update",
        type=str,
        choices=("grad", "ema"),
        default="grad",
        help="prototype update mode",
    )
    proto.add_argument("--ema_beta", type=float, default=0.03)
    proto.add_argument("--ema_update_freq", type=int, default=1)
    proto.add_argument("--ema_normalize_proto", type=_bool, default=True)
    proto.add_argument("--ema_detach", type=_bool, default=True)
    proto.add_argument(
        "--ema_init",
        type=str,
        choices=("random", "sample_h", "farthest_h", "kmeans_h"),
        default="random",
    )
    proto.add_argument("--ema_reinit_dead", type=_bool, default=False)
    proto.add_argument("--ema_dead_threshold", type=float, default=1e-4)
    proto.add_argument("--ema_reinit_patience", type=int, default=20)
    proto.add_argument("--ema_warmup_epochs", type=int, default=0)
    proto.add_argument("--ema_min_count", type=float, default=1e-8)
    proto.add_argument(
        "--proto_init_mode",
        type=str,
        choices=("default", "gaussian_normalized", "gaussian_scaled", "qr_orthogonal"),
        default="default",
    )
    proto.add_argument("--proto_init_gain", type=float, default=1.0)
    proto.add_argument("--use_proto_orthogonal_constraint", type=_bool, default=False)
    proto.add_argument(
        "--proto_orth_constraint_type",
        type=str,
        choices=("none", "soft_repulsion"),
        default="none",
    )
    proto.add_argument("--proto_orth_lambda", type=float, default=0.0)
    proto.add_argument("--proto_orth_every", type=int, default=1)
    proto.add_argument("--proto_orth_normalize", type=_bool, default=True)
    proto.add_argument("--proto_orth_target_norm", type=float, default=-1.0)
    proto.add_argument("--use_proto_pre_encode", type=_bool, default=False)
    proto.add_argument(
        "--pre_encode_fusion",
        type=str,
        choices=(
            "residual",
            "add",
            "concat_linear",
            "concat_mlp",
            "gate",
            "context_only",
            "router_hadamard_gate",
        ),
        default="residual",
    )
    proto.add_argument("--pre_encode_gamma", type=float, default=1.0)
    proto.add_argument("--pre_encode_use_detached_q", type=_bool, default=True)
    proto.add_argument("--pre_encode_share_router", type=_bool, default=True)
    proto.add_argument("--pre_encode_gate_learnable_gamma", type=_bool, default=True)
    proto.add_argument("--pre_encode_gate_init_gamma", type=float, default=0.0)
    proto.add_argument("--pre_encode_gate_use_sparse_q", type=_bool, default=True)
    proto.add_argument("--use_proto_post_decode", type=_bool, default=False)
    proto.add_argument(
        "--post_decode_fusion",
        type=str,
        choices=(
            "residual",
            "add",
            "concat_linear",
            "concat_mlp",
            "gate",
            "context_only",
            "router_hadamard_decode",
            "context_hadamard_decode",
        ),
        default="residual",
    )
    proto.add_argument("--post_decode_gamma", type=float, default=1.0)
    proto.add_argument("--post_decode_use_detached_q", type=_bool, default=True)
    proto.add_argument("--post_decode_share_router", type=_bool, default=True)
    proto.add_argument("--post_decode_gate_learnable_gamma", type=_bool, default=True)
    proto.add_argument("--post_decode_gate_init_gamma", type=float, default=0.0)
    proto.add_argument("--post_decode_gate_use_sparse_q", type=_bool, default=True)
    proto.add_argument(
        "--proto_stage_mode",
        type=str,
        choices=("current", "post_decode", "encode_decode", "encode_only"),
        default="current",
    )
    proto.add_argument(
        "--ema_update_stage",
        type=str,
        choices=("current", "pre", "post", "both"),
        default="current",
    )
    proto.add_argument(
        "--pi_update_stage",
        type=str,
        choices=("current", "pre", "post", "both"),
        default="current",
    )
    proto.add_argument("--use_e_step_kl_loss", type=_bool, default=False)
    proto.add_argument("--e_step_kl_lambda", type=float, default=0.0)
    proto.add_argument(
        "--e_step_kl_stage",
        type=str,
        choices=("pre", "post", "both", "current"),
        default="current",
    )
    proto.add_argument("--e_step_kl_use_sparse_q", type=_bool, default=False)
    proto.add_argument("--e_step_kl_detach_pi", type=_bool, default=True)
    proto.add_argument(
        "--e_step_kl_objective",
        type=str,
        choices=("forward", "reverse"),
        default="forward",
    )
    proto.add_argument("--use_proto_orthogonal_regularizer", type=_bool, default=False)
    proto.add_argument("--proto_orth_reg_lambda", type=float, default=0.0)
    proto.add_argument(
        "--proto_orth_reg_target",
        type=str,
        choices=("identity", "offdiag"),
        default="offdiag",
    )
    proto.add_argument("--use_router_gate_fusion", type=_bool, default=False)
    proto.add_argument(
        "--router_gate_stage",
        type=str,
        choices=("none", "pre", "post", "current"),
        default="none",
    )
    proto.add_argument(
        "--router_gate_type",
        type=str,
        choices=(
            "router_scale_gate",
            "router_residual_gate",
            "router_gate",
            "router_hadamard_gate",
        ),
        default="router_scale_gate",
    )
    proto.add_argument("--router_gate_use_sparse_q", type=_bool, default=True)
    proto.add_argument("--router_gate_detach_q", type=_bool, default=True)
    proto.add_argument("--router_gate_gamma", type=float, default=0.1)
    proto.add_argument("--router_gate_fixed_gamma", type=float, default=0.1)
    proto.add_argument("--router_gate_learnable_gamma", type=_bool, default=True)
    proto.add_argument("--router_gate_init_gamma", type=float, default=0.0)
    proto.add_argument(
        "--ema_context_source",
        type=str,
        choices=("mu", "bank"),
        default="mu",
        help="mu keeps node-prototype-node aggregation; bank is diagnostic only",
    )
    proto.add_argument("--use_mixture_pi", type=_bool, default=False)
    proto.add_argument("--use_dirichlet_pi", type=_bool, default=False)
    proto.add_argument("--lambda_pi", type=float, default=0.0)
    proto.add_argument("--dirichlet_alpha", type=float, default=1.0)
    proto.add_argument(
        "--pi_update_source",
        type=str,
        choices=("dense", "sparse"),
        default="dense",
    )
    proto.add_argument("--pi_update_momentum", type=float, default=0.99)
    proto.add_argument("--pi_warmup_epochs", type=int, default=50)
    proto.add_argument("--pi_update_interval", type=int, default=1)
    proto.add_argument("--pi_eps", type=float, default=1e-12)
    proto.add_argument("--log_pi_clamp_min", type=float, default=-20.0)
    proto.add_argument("--log_pi_clamp_max", type=float, default=0.0)
    proto.add_argument("--use_usage_balance_loss", type=_bool, default=False)
    proto.add_argument("--usage_balance_lambda", type=float, default=0.0)
    proto.add_argument(
        "--usage_balance_source",
        type=str,
        choices=("dense", "sparse"),
        default="sparse",
    )
    proto.add_argument("--usage_balance_detach", type=_bool, default=False)
    proto.add_argument("--usage_balance_eps", type=float, default=1e-12)
    proto.add_argument("--active_proto_mask", type=str, default="")
    proto.add_argument(
        "--pruning_method",
        type=str,
        choices=("usage", "random", "pi"),
        default="usage",
    )
    proto.add_argument("--keep_num", type=int, default=0)
    proto.add_argument("--em_mode", type=_bool, default=False)
    proto.add_argument("--em_detach_q_in_m_step", type=_bool, default=False)
    proto.add_argument("--em_force_proto_update_ema", type=_bool, default=False)

    loss_g = parser.add_argument_group("Auxiliary Losses")
    loss_g.add_argument("--use_balance_loss", type=_bool, default=False)
    loss_g.add_argument("--use_entropy_loss", type=_bool, default=False)
    loss_g.add_argument("--use_proto_sep", type=_bool, default=False)
    loss_g.add_argument("--lambda_balance", type=float, default=0.01)
    loss_g.add_argument("--lambda_entropy", type=float, default=0.01)
    loss_g.add_argument("--lambda_sep", type=float, default=0.001)
    loss_g.add_argument(
        "--entropy_direction",
        type=str,
        default="sparse",
        help="sparse | smooth",
    )
    loss_g.add_argument(
        "--proto_sep_mode",
        type=str,
        default="cosine",
        help="cosine | ortho",
    )
    loss_g.add_argument("--proto_sep_margin", type=float, default=0.1)

    train_g = parser.add_argument_group("Training")
    train_g.add_argument("--lr", type=float, default=0.01)
    train_g.add_argument("--plr", type=float, default=None, help="[deprecated] use --lr")
    train_g.add_argument("--weight_decay", type=float, default=5e-4)
    train_g.add_argument("--seed", type=int, default=123)
    train_g.add_argument("--num_epochs", type=int, default=500)
    train_g.add_argument("--patience", type=int, default=500)
    train_g.add_argument(
        "--num_epochs_max",
        type=int,
        default=None,
        help="[deprecated] use --num_epochs",
    )

    return parser

def normalize_args(parsed_args):
    if parsed_args.backbone is not None:
        parsed_args.backbone_type = parsed_args.backbone
    else:
        parsed_args.backbone = parsed_args.backbone_type

    if parsed_args.proir_layers is not None:
        parsed_args.num_layers = parsed_args.proir_layers
    else:
        parsed_args.proir_layers = parsed_args.num_layers

    legacy_hidden = (
        parsed_args.p_hidden if parsed_args.p_hidden is not None else parsed_args.n
    )
    if legacy_hidden is not None:
        parsed_args.hidden_dim = legacy_hidden
    parsed_args.p_hidden = parsed_args.hidden_dim
    parsed_args.n = parsed_args.hidden_dim

    if parsed_args.pdr is not None:
        parsed_args.dropout = parsed_args.pdr
    else:
        parsed_args.pdr = parsed_args.dropout

    if parsed_args.plr is not None:
        parsed_args.lr = parsed_args.plr
    else:
        parsed_args.plr = parsed_args.lr

    if parsed_args.num_epochs_max is not None:
        parsed_args.num_epochs = parsed_args.num_epochs_max
    else:
        parsed_args.num_epochs_max = parsed_args.num_epochs

    if parsed_args.em_mode:
        forced = []
        if not parsed_args.use_prototype_router:
            parsed_args.use_prototype_router = True
            forced.append("use_prototype_router=true")
        if parsed_args.proto_update != "ema":
            parsed_args.proto_update = "ema"
            forced.append("proto_update=ema")
        if not parsed_args.use_topk:
            parsed_args.use_topk = True
            forced.append("use_topk=true")
        if not parsed_args.use_mixture_pi:
            parsed_args.use_mixture_pi = True
            forced.append("use_mixture_pi=true")
        if not parsed_args.use_dirichlet_pi:
            parsed_args.use_dirichlet_pi = True
            forced.append("use_dirichlet_pi=true")
        if forced:
            warnings.warn(
                "em_mode=true forces EM-clean prototype settings: "
                + ", ".join(forced),
                UserWarning,
                stacklevel=2,
            )

    if parsed_args.proto_stage_mode == "post_decode":
        parsed_args.use_proto_post_decode = True
    elif parsed_args.proto_stage_mode == "encode_decode":
        parsed_args.use_proto_pre_encode = True
        parsed_args.use_proto_post_decode = True
    elif parsed_args.proto_stage_mode == "encode_only":
        parsed_args.use_proto_pre_encode = True
        parsed_args.use_proto_post_decode = False

    if parsed_args.em_mode:
        if parsed_args.use_mixture_pi and float(parsed_args.lambda_pi) == 0.0:
            warnings.warn(
                "em_mode=true with use_mixture_pi=true and lambda_pi=0: "
                "pi will be updated but will not affect E-step assignment because lambda_pi=0.",
                UserWarning,
                stacklevel=2,
            )
        if parsed_args.use_topk and parsed_args.pi_update_source == "dense":
            warnings.warn(
                "em_mode=true with use_topk=true and pi_update_source=dense: "
                "Dirichlet pi update will use dense q while the EM-clean M-step usually uses sparse q.",
                UserWarning,
                stacklevel=2,
            )

    if parsed_args.em_force_proto_update_ema and parsed_args.proto_update != "ema":
        parsed_args.proto_update = "ema"
        warnings.warn(
            "em_force_proto_update_ema=true forces proto_update=ema",
            UserWarning,
            stacklevel=2,
        )

    return parsed_args

def parse_args(argv=None):
    """Parse CLI args and apply deprecated alias backfills."""
    return normalize_args(build_parser().parse_args(argv))

# Backward-compatible symbol for code that imports args.args. It intentionally
# stays None on import so external CLI flags are not parsed as a side effect.
args = None

if __name__ == "__main__":
    args = parse_args()
