import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from args import parse_args
from models.full_model import FullModel
from utils.config import ModelConfig


class TinyBackbone(nn.Module):
    def __init__(self, in_channels=4, hidden_dim=8):
        super().__init__()
        self.linear = nn.Linear(in_channels, hidden_dim)

    def forward(self, data):
        return {"node_emb": self.linear(data.x), "aux": None}


class TinyData:
    pass


def make_data(num_nodes=12, in_channels=4):
    data = TinyData()
    data.x = torch.randn(num_nodes, in_channels)
    data.y = torch.arange(num_nodes) % 3
    data.edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    return data


def make_cfg(proto_update="grad", ema_init="random", **overrides):
    cfg = ModelConfig(
        in_channels=4,
        out_channels=3,
        backbone_type="tuned_gcn",
        num_layers=2,
        hidden_dim=8,
        dropout=0.0,
        use_prototype_router=True,
        num_prototypes=4,
        assign_type="dot",
        use_topk=True,
        topk_assign=2,
        aggr_mode="mean",
        fusion_type="residual",
        residual_gamma=0.01,
        proto_update=proto_update,
        ema_beta=0.2,
        ema_init=ema_init,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def build_tiny_model(proto_update="grad", ema_init="random"):
    cfg = make_cfg(proto_update=proto_update, ema_init=ema_init)
    return FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim)), cfg


def optimizer_param_ids(optimizer):
    return {id(p) for group in optimizer.param_groups for p in group["params"]}


def test_grad_update_keeps_prototype_bank_in_optimizer():
    model, _cfg = build_tiny_model("grad")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    assert id(model.proto_bank.prototypes) in optimizer_param_ids(optimizer)


def test_ema_update_excludes_prototype_bank_from_optimizer():
    model, _cfg = build_tiny_model("ema")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    assert id(model.proto_bank.prototypes) not in optimizer_param_ids(optimizer)
    assert "prototypes" not in dict(model.named_parameters())


def test_em_mode_normalization_forces_ema_router_topk_and_pi():
    with pytest.warns(UserWarning):
        parsed = parse_args(
            [
                "--em_mode", "true",
                "--use_prototype_router", "false",
                "--proto_update", "grad",
                "--use_topk", "false",
                "--use_mixture_pi", "false",
                "--use_dirichlet_pi", "false",
            ]
        )

    assert parsed.em_mode is True
    assert parsed.use_prototype_router is True
    assert parsed.proto_update == "ema"
    assert parsed.use_topk is True
    assert parsed.use_mixture_pi is True
    assert parsed.use_dirichlet_pi is True


def test_em_mode_warns_when_pi_is_enabled_with_zero_lambda_or_dense_source():
    with pytest.warns(UserWarning) as warnings:
        parsed = parse_args(
            [
                "--em_mode", "true",
                "--lambda_pi", "0",
                "--pi_update_source", "dense",
            ]
        )

    messages = "\n".join(str(item.message) for item in warnings)
    assert parsed.lambda_pi == 0.0
    assert "lambda_pi=0" in messages
    assert "pi_update_source=dense" in messages


def test_em_detach_outputs_m_step_assignments_without_grad():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_mixture_pi=True,
        use_dirichlet_pi=True,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())

    assert "assign_m_step" in out
    assert "assign_sparse_m_step" in out
    assert out["assign"].requires_grad
    assert out["assign_m_step"].requires_grad is False
    assert out["assign_sparse_m_step"].requires_grad is False
    assert torch.allclose(
        out["assign_sparse_m_step"].sum(dim=-1),
        torch.ones(out["assign_sparse_m_step"].size(0)),
        atol=1e-6,
    )


def test_em_usage_balance_uses_detached_m_step_assignment():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_usage_balance_loss=True,
        usage_balance_lambda=5e-4,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())

    stats = model.compute_usage_balance_loss(out)

    assert stats["loss"].requires_grad is False
    assert stats["weighted_loss"].requires_grad is False


def test_em_updates_use_m_step_assignment_for_pi_and_ema():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        pi_update_source="sparse",
        pi_warmup_epochs=0,
        pi_update_momentum=0.0,
        ema_beta=0.5,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    h = torch.randn(6, cfg.hidden_dim)
    one_hot = torch.zeros(6, cfg.num_prototypes)
    one_hot[:, 0] = 1.0
    uniform = torch.full((6, cfg.num_prototypes), 1.0 / cfg.num_prototypes)
    before = model.proto_bank().detach().clone()

    stats = model.update_prototypes_from_output(
        {
            "assign": one_hot.requires_grad_(),
            "assign_sparse": one_hot,
            "assign_m_step": uniform,
            "assign_sparse_m_step": uniform,
            "local_emb": h.requires_grad_(),
        },
        epoch=0,
    )

    assert stats["ema_update_delta"] >= 0.0
    assert model.proto_bank().shape == before.shape
    assert torch.isfinite(model.proto_bank()).all()
    assert torch.allclose(model.routing_layers[0].prototype_pi.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(
        model.routing_layers[0].prototype_pi,
        torch.full((cfg.num_prototypes,), 1.0 / cfg.num_prototypes),
        atol=1e-6,
    )


def test_active_proto_mask_all_ones_matches_unpruned_eval():
    cfg = make_cfg("ema", em_mode=True, em_detach_q_in_m_step=True)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()
    model.eval()

    with torch.no_grad():
        unpruned = model(data)
        model.set_active_proto_mask(torch.ones(cfg.num_prototypes, dtype=torch.bool))
        masked = model(data)

    assert torch.allclose(unpruned["logits"], masked["logits"], atol=1e-6)
    assert torch.allclose(unpruned["assign_sparse_m_step"], masked["assign_sparse_m_step"], atol=1e-6)
    model.clear_active_proto_mask()


def test_active_proto_mask_renormalizes_and_zeros_pruned_assignments():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        num_prototypes=20,
        topk_assign=8,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data(num_nodes=10)
    active = torch.zeros(cfg.num_prototypes, dtype=torch.bool)
    active[:16] = True
    model.set_active_proto_mask(active)

    with torch.no_grad():
        out = model(data)

    q = out["assign_sparse_m_step"]
    assert torch.allclose(q.sum(dim=-1), torch.ones(q.size(0)), atol=1e-6)
    assert torch.allclose(q[:, 16:], torch.zeros_like(q[:, 16:]), atol=1e-7)
    assert torch.isfinite(q).all()


def test_active_proto_mask_eval_does_not_mutate_parameters_or_buffers():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_mixture_pi=True,
        use_dirichlet_pi=True,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()
    active = torch.zeros(cfg.num_prototypes, dtype=torch.bool)
    active[:2] = True
    state_before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.eval()
    model.set_active_proto_mask(active)

    with torch.no_grad():
        out = model(data)

    assert torch.isfinite(out["assign"]).all()
    assert torch.isfinite(out["proto"]).all()
    assert torch.isfinite(out["prototype_pi"]).all()
    for name, before in state_before.items():
        if name.endswith("active_proto_mask"):
            continue
        assert torch.allclose(before, model.state_dict()[name])


def test_active_proto_mask_is_not_persistent_in_state_dict():
    cfg = make_cfg("ema", em_mode=True, em_detach_q_in_m_step=True)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    active = torch.zeros(cfg.num_prototypes, dtype=torch.bool)
    active[:2] = True
    model.set_active_proto_mask(active)

    assert all("active_proto_mask" not in key for key in model.state_dict())

    fresh = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    fresh.load_state_dict(model.state_dict())
    assert torch.all(fresh.routing_layers[0].active_proto_mask)


def offdiag_abs_cosine(proto: torch.Tensor) -> torch.Tensor:
    unit = F.normalize(proto.detach(), p=2, dim=-1)
    cosine = unit @ unit.T
    eye = torch.eye(cosine.size(0), dtype=torch.bool)
    return cosine[~eye].abs()


def test_gaussian_normalized_proto_init_has_unit_rows():
    cfg = make_cfg("ema", proto_init_mode="gaussian_normalized")
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    norms = model.proto_bank().norm(dim=-1)

    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_gaussian_scaled_proto_init_uses_gain_for_row_norms():
    cfg_small = make_cfg("ema", proto_init_mode="gaussian_scaled", proto_init_gain=0.5)
    cfg_large = make_cfg("ema", proto_init_mode="gaussian_scaled", proto_init_gain=2.0)
    small = FullModel(cfg_small, TinyBackbone(cfg_small.in_channels, cfg_small.hidden_dim))
    large = FullModel(cfg_large, TinyBackbone(cfg_large.in_channels, cfg_large.hidden_dim))

    assert torch.allclose(
        small.proto_bank().norm(dim=-1),
        torch.full((cfg_small.num_prototypes,), 0.5),
        atol=1e-6,
    )
    assert torch.allclose(
        large.proto_bank().norm(dim=-1),
        torch.full((cfg_large.num_prototypes,), 2.0),
        atol=1e-6,
    )


def test_qr_orthogonal_proto_init_has_small_offdiag_when_possible():
    cfg = make_cfg("ema", proto_init_mode="qr_orthogonal")
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))

    assert model.proto_bank.strict_orthogonal_possible is True
    assert offdiag_abs_cosine(model.proto_bank()).max() < 1e-5


def test_qr_orthogonal_proto_init_warns_and_falls_back_when_overcomplete():
    cfg = make_cfg("ema", num_prototypes=10, hidden_dim=4, proto_init_mode="qr_orthogonal")
    with pytest.warns(UserWarning, match="strict row-wise orthogonality is impossible"):
        model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))

    assert model.proto_bank.strict_orthogonal_possible is False
    norms = model.proto_bank().norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_soft_repulsion_reduces_similarity_and_preserves_target_norm():
    cfg = make_cfg(
        "ema",
        num_prototypes=4,
        hidden_dim=8,
        use_proto_orthogonal_constraint=True,
        proto_orth_constraint_type="soft_repulsion",
        proto_orth_lambda=0.05,
        proto_orth_target_norm=1.0,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    similar = torch.zeros(cfg.num_prototypes, cfg.hidden_dim)
    similar[:, 0] = 1.0
    similar[:, 1] = torch.linspace(0.0, 0.03, cfg.num_prototypes)
    similar = F.normalize(similar, p=2, dim=-1)
    model.proto_bank.prototypes.copy_(similar)
    before = model.proto_bank.orthogonality_stats()["prototype_mean_abs_offdiag_cos"]

    stats = model.proto_bank.apply_orthogonal_constraint()
    after = model.proto_bank.orthogonality_stats()["prototype_mean_abs_offdiag_cos"]

    assert stats["proto_orth_update_count"] == 1
    assert model.proto_bank().shape == similar.shape
    assert torch.isfinite(model.proto_bank()).all()
    assert torch.allclose(model.proto_bank().norm(dim=-1), torch.ones(cfg.num_prototypes), atol=1e-5)
    assert after < before


def test_soft_repulsion_runs_after_ema_update_but_not_eval_forward():
    cfg = make_cfg(
        "ema",
        use_proto_orthogonal_constraint=True,
        proto_orth_constraint_type="soft_repulsion",
        proto_orth_lambda=0.01,
        proto_orth_every=1,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()
    out = model(data)
    before_count = model.proto_bank.proto_orth_update_count

    stats = model.update_prototypes_from_output(out, epoch=0)

    assert stats["proto_orth_update_count"] == before_count + 1
    count_after_update = model.proto_bank.proto_orth_update_count
    model.eval()
    with torch.no_grad():
        _ = model(data)
    assert model.proto_bank.proto_orth_update_count == count_after_update


def test_proto_stage_current_keeps_existing_forward_keys_and_logits_shape():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        proto_stage_mode="current",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()

    out = model(data)

    assert out["logits"].shape == (data.x.size(0), cfg.out_channels)
    assert out["assign_sparse_m_step"].shape == (data.x.size(0), cfg.num_prototypes)
    assert out.get("context_pre") is None
    assert out.get("context_post") is None


def test_proto_pre_encode_records_context_and_keeps_logits_shape():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_proto_pre_encode=True,
        proto_stage_mode="encode_decode",
        use_proto_post_decode=False,
        pre_encode_fusion="residual",
        pre_encode_gamma=0.5,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()

    out = model(data)

    assert out["context_pre"].shape == (data.x.size(0), cfg.hidden_dim)
    assert out["h_pre_encoded"].shape == (data.x.size(0), cfg.hidden_dim)
    assert out["logits"].shape == (data.x.size(0), cfg.out_channels)
    assert torch.allclose(out["assign_sparse_pre_m_step"].sum(dim=-1), torch.ones(data.x.size(0)), atol=1e-6)
    assert torch.isfinite(out["logits"]).all()


def test_proto_post_decode_records_context_and_keeps_logits_shape():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_proto_post_decode=True,
        proto_stage_mode="post_decode",
        post_decode_fusion="residual",
        post_decode_gamma=1.0,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()

    out = model(data)

    assert out["context_post"].shape == (data.x.size(0), cfg.hidden_dim)
    assert out["h_post_decoded"].shape == (data.x.size(0), cfg.hidden_dim)
    assert out["logits"].shape == (data.x.size(0), cfg.out_channels)
    assert torch.allclose(out["assign_sparse_post_m_step"].sum(dim=-1), torch.ones(data.x.size(0)), atol=1e-6)
    assert torch.isfinite(out["logits"]).all()


def test_encode_decode_with_kl_and_orth_regularizer_records_losses():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        proto_stage_mode="encode_decode",
        use_proto_pre_encode=True,
        use_proto_post_decode=True,
        use_e_step_kl_loss=True,
        e_step_kl_lambda=1e-4,
        e_step_kl_stage="post",
        use_proto_orthogonal_regularizer=True,
        proto_orth_reg_lambda=1e-4,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())
    aux = model.compute_em_auxiliary_losses(out)

    assert "e_step_kl_value" in out
    assert "proto_orth_reg_value" in out
    assert aux["e_step_kl_value"] >= 0.0
    assert aux["proto_orth_reg_value"] >= 0.0
    assert torch.isfinite(aux["weighted_loss"])


def test_ema_and_pi_update_can_use_post_stage_assignment():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        proto_stage_mode="post_decode",
        use_proto_post_decode=True,
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        pi_update_source="sparse",
        pi_warmup_epochs=0,
        pi_update_momentum=0.0,
        ema_update_stage="post",
        pi_update_stage="post",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())

    stats = model.update_prototypes_from_output(out, epoch=0)

    assert stats["ema_update_delta"] >= 0.0
    assert torch.allclose(model.routing_layers[-1].prototype_pi.sum(), torch.tensor(1.0), atol=1e-6)


def test_router_scale_gate_post_stage_is_identity_at_zero_gamma():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_router_gate_fusion=True,
        router_gate_stage="post",
        router_gate_type="router_scale_gate",
        router_gate_learnable_gamma=True,
        router_gate_init_gamma=0.0,
        router_gate_use_sparse_q=True,
        router_gate_detach_q=True,
        ema_update_stage="post",
        pi_update_stage="post",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())

    assert out["router_gate_stage"] == "post"
    assert out["router_gate_value"].shape == out["local_emb"].shape
    assert torch.allclose(out["router_gate_output"], out["local_emb"], atol=1e-6)
    assert out["router_gate_q"].requires_grad is False
    assert torch.isfinite(out["logits"]).all()


def test_router_gate_pre_stage_keeps_logits_shape_and_sparse_rows_sum():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_router_gate_fusion=True,
        router_gate_stage="pre",
        router_gate_type="router_residual_gate",
        router_gate_use_sparse_q=True,
        router_gate_detach_q=True,
        ema_update_stage="pre",
        pi_update_stage="pre",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()
    out = model(data)

    assert out["logits"].shape == (data.x.size(0), cfg.out_channels)
    assert out["router_gate_stage"] == "pre"
    assert out["router_gate_value"].shape == out["h_pre_encoded"].shape
    assert torch.allclose(out["assign_sparse_pre_m_step"].sum(dim=-1), torch.ones(data.x.size(0)), atol=1e-6)
    assert torch.isfinite(out["router_gate_output"]).all()


def test_router_gate_kl_uses_non_detached_assignment_when_requested():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_router_gate_fusion=True,
        router_gate_stage="post",
        router_gate_type="router_scale_gate",
        router_gate_use_sparse_q=True,
        router_gate_detach_q=True,
        use_e_step_kl_loss=True,
        e_step_kl_lambda=1e-4,
        e_step_kl_stage="post",
        e_step_kl_use_sparse_q=False,
        use_proto_orthogonal_constraint=True,
        proto_orth_constraint_type="soft_repulsion",
        proto_orth_lambda=1e-4,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())
    aux = model.compute_em_auxiliary_losses(out)

    assert out["assign_post"].requires_grad
    assert out["router_gate_q"].requires_grad is False
    assert aux["e_step_kl_value"] >= 0.0
    assert torch.isfinite(aux["weighted_loss"])


def test_router_hadamard_gate_post_stage_is_identity_at_zero_gamma():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        use_router_gate_fusion=True,
        router_gate_stage="post",
        router_gate_type="router_hadamard_gate",
        router_gate_learnable_gamma=True,
        router_gate_init_gamma=0.0,
        router_gate_use_sparse_q=True,
        router_gate_detach_q=True,
        ema_update_stage="post",
        pi_update_stage="post",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())

    assert out["router_gate_value"].shape == out["local_emb"].shape
    assert torch.allclose(out["router_gate_output"], out["local_emb"], atol=1e-6)
    assert math.isclose(out["router_gate_final_gamma"], 0.0, abs_tol=1e-7)


def test_pre_encode_router_hadamard_gate_records_gate_stats():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        proto_stage_mode="encode_only",
        use_proto_pre_encode=True,
        pre_encode_fusion="router_hadamard_gate",
        pre_encode_use_detached_q=True,
        pre_encode_gate_learnable_gamma=True,
        pre_encode_gate_init_gamma=0.0,
        pre_encode_gate_use_sparse_q=True,
        ema_update_stage="pre",
        pi_update_stage="pre",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()
    out = model(data)

    assert out["h_pre_encoded"].shape == (data.x.size(0), cfg.hidden_dim)
    assert torch.allclose(out["assign_sparse_pre_m_step"].sum(dim=-1), torch.ones(data.x.size(0)), atol=1e-6)
    assert math.isclose(out["pre_gate_gamma_final"], 0.0, abs_tol=1e-7)
    assert out["pre_gate_value"].shape == out["h_pre_encoded"].shape
    assert torch.isfinite(out["logits"]).all()


def test_context_hadamard_post_decode_records_context_and_gate_stats():
    cfg = make_cfg(
        "ema",
        em_mode=True,
        em_detach_q_in_m_step=True,
        proto_stage_mode="post_decode",
        use_proto_post_decode=True,
        post_decode_fusion="context_hadamard_decode",
        post_decode_use_detached_q=True,
        post_decode_gate_learnable_gamma=True,
        post_decode_gate_init_gamma=0.0,
        post_decode_gate_use_sparse_q=True,
        ema_update_stage="post",
        pi_update_stage="post",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()
    out = model(data)

    assert out["context_post"].shape == (data.x.size(0), cfg.hidden_dim)
    assert out["h_post_decoded"].shape == (data.x.size(0), cfg.hidden_dim)
    assert out["post_gate_value"].shape == out["h_post_decoded"].shape
    assert math.isclose(out["post_gate_gamma_final"], 0.0, abs_tol=1e-7)
    assert torch.isfinite(out["logits"]).all()


def test_ema_update_changes_prototype_bank():
    model, _cfg = build_tiny_model("ema")
    data = make_data()
    out = model(data)
    before = model.proto_bank().detach().clone()

    stats = model.update_prototypes_from_output(out, epoch=0)

    assert stats["ema_update_delta"] > 0.0
    assert not torch.allclose(before, model.proto_bank())


def test_topk_assignment_rows_sum_to_one():
    model, _cfg = build_tiny_model("ema")
    out = model(make_data())
    q = out["assign_sparse"]

    assert torch.allclose(q.sum(dim=-1), torch.ones(q.size(0)), atol=1e-6)
    assert torch.isfinite(q).all()


def test_diagnostics_record_dense_and_sparse_entropy_separately():
    model, _cfg = build_tiny_model("ema")
    out = model(make_data(num_nodes=16))
    diag = out["prototype_diagnostics"]

    assert "assignment_entropy_dense" in diag
    assert "assignment_entropy_sparse" in diag
    assert diag["assignment_entropy_mean"] == diag["assignment_entropy_dense"]
    assert diag["assignment_entropy_sparse"] <= math.log(2) + 1e-5


def test_diagnostics_record_top5_cosine_mean():
    cfg = make_cfg("ema")
    cfg.num_prototypes = 8
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data(num_nodes=20))
    diag = out["prototype_diagnostics"]

    assert "prototype_cosine_top5_max_mean" in diag
    assert math.isfinite(diag["prototype_cosine_top5_max_mean"])
    assert diag["prototype_cosine_top5_max_mean"] <= diag["prototype_cosine_max_offdiag"] + 1e-6


@pytest.mark.parametrize("ema_init", ["sample_h", "farthest_h", "kmeans_h"])
def test_h_based_initializers_have_shape_and_normal_norms(ema_init):
    model, cfg = build_tiny_model("ema", ema_init=ema_init)
    out = model(make_data(num_nodes=20))
    proto = model.proto_bank()

    assert out["proto"].shape == (cfg.num_prototypes, cfg.hidden_dim)
    assert torch.isfinite(proto).all()
    assert torch.allclose(proto.norm(dim=-1), torch.ones(cfg.num_prototypes), atol=1e-5)


def test_empty_or_low_count_prototypes_do_not_create_nan():
    model, _cfg = build_tiny_model("ema")
    h = torch.randn(6, 8)
    q = torch.zeros(6, 4)
    q[:, 0] = 1.0

    stats = model.proto_bank.update_ema(h, q)

    assert torch.isfinite(model.proto_bank()).all()
    assert math.isfinite(stats["ema_update_delta"])
    assert stats["dead_proto_count"] == 3


@pytest.mark.parametrize("proto_update", ["grad", "ema"])
def test_forward_backward_runs_for_grad_and_ema(proto_update):
    model, cfg = build_tiny_model(proto_update)
    data = make_data()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    out = model(data)
    loss = F.cross_entropy(out["logits"], data.y)
    loss.backward()
    optimizer.step()
    if proto_update == "ema":
        model.update_prototypes_from_output(out, epoch=0)

    assert torch.isfinite(out["logits"]).all()


def test_mixture_pi_default_off_ignores_nonuniform_pi():
    cfg = make_cfg("grad", use_mixture_pi=False)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data(num_nodes=10)

    out_before = model(data)["assign"].detach()
    model.routing_layers[0].prototype_pi.copy_(torch.tensor([0.97, 0.01, 0.01, 0.01]))
    out_after = model(data)["assign"].detach()

    assert torch.allclose(out_before, out_after, atol=1e-6)


def test_prototype_pi_buffer_starts_uniform():
    cfg = make_cfg("grad", use_mixture_pi=True)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    pi = model.routing_layers[0].prototype_pi

    assert pi.shape == (cfg.num_prototypes,)
    assert torch.allclose(pi.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(pi, torch.full_like(pi, 1.0 / cfg.num_prototypes))


def test_log_pi_biases_assignments_for_equal_similarity():
    cfg = make_cfg("grad", use_mixture_pi=True, lambda_pi=1.0)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    layer = model.routing_layers[0]
    h = torch.zeros(3, cfg.hidden_dim)
    p = torch.zeros(cfg.num_prototypes, cfg.hidden_dim)
    layer.prototype_pi.copy_(torch.tensor([0.7, 0.1, 0.1, 0.1]))

    assign = layer.compute_assignment(h, p)

    assert torch.all(assign[:, 0] > assign[:, 1])
    assert torch.allclose(assign[0], layer.prototype_pi, atol=1e-6)


def test_lambda_zero_mixture_pi_matches_no_pi_assignment():
    h = torch.randn(5, 8)
    p = torch.randn(4, 8)
    no_pi = FullModel(
        make_cfg("grad", use_topk=False, use_mixture_pi=False),
        TinyBackbone(4, 8),
    ).routing_layers[0]
    lambda_zero = FullModel(
        make_cfg("grad", use_topk=False, use_mixture_pi=True, lambda_pi=0.0),
        TinyBackbone(4, 8),
    ).routing_layers[0]
    lambda_zero.prototype_pi.copy_(torch.tensor([0.97, 0.01, 0.01, 0.01]))

    assert torch.allclose(
        lambda_zero.compute_assignment(h, p),
        no_pi.compute_assignment(h, p),
        atol=1e-6,
    )


def test_lambda_zero_mixture_pi_matches_no_pi_full_forward_path():
    torch.manual_seed(7)
    data = make_data(num_nodes=10)
    no_pi_cfg = make_cfg(
        "grad",
        use_mixture_pi=False,
        use_dirichlet_pi=False,
        lambda_pi=0.0,
        ema_context_source="bank",
    )
    pi_zero_cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=False,
        lambda_pi=0.0,
        ema_context_source="bank",
    )
    no_pi = FullModel(no_pi_cfg, TinyBackbone(no_pi_cfg.in_channels, no_pi_cfg.hidden_dim))
    pi_zero = FullModel(pi_zero_cfg, TinyBackbone(pi_zero_cfg.in_channels, pi_zero_cfg.hidden_dim))
    pi_zero.load_state_dict(no_pi.state_dict())
    no_pi.eval()
    pi_zero.eval()

    with torch.no_grad():
        h = no_pi.backbone(data)["node_emb"]
        p = no_pi.proto_bank()
        route_logits_no_pi = no_pi.routing_layers[0].route_logits(h, p)
        route_logits_pi_zero = pi_zero.routing_layers[0].route_logits(h, p)
        out_no_pi = no_pi(data)
        out_pi_zero = pi_zero(data)

    assert torch.max(torch.abs(route_logits_no_pi - route_logits_pi_zero)).item() <= 1e-7
    assert torch.max(torch.abs(out_no_pi["assign"] - out_pi_zero["assign"])).item() <= 1e-7
    assert torch.max(torch.abs(out_no_pi["assign_sparse"] - out_pi_zero["assign_sparse"])).item() <= 1e-7
    assert torch.max(torch.abs(out_no_pi["global_emb"] - out_pi_zero["global_emb"])).item() <= 1e-7
    assert torch.max(torch.abs(out_no_pi["logits"] - out_pi_zero["logits"])).item() <= 1e-7


def test_log_pi_bias_is_clamped_to_configured_range():
    cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        lambda_pi=1.0,
        pi_eps=0.0,
        log_pi_clamp_min=-2.0,
        log_pi_clamp_max=-0.1,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    layer = model.routing_layers[0]
    layer.prototype_pi.copy_(torch.tensor([1e-8, 0.2, 0.3, 0.5]))

    bias = layer.log_pi_bias(device=torch.device("cpu"), dtype=torch.float32)

    assert torch.all(bias >= -2.0)
    assert torch.all(bias <= -0.1)
    assert torch.allclose(bias[0], torch.tensor(-2.0))


def test_dirichlet_pi_update_matches_posterior_mean_and_alpha_smooths():
    cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        dirichlet_alpha=1.0,
        pi_update_momentum=0.0,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    layer = model.routing_layers[0]
    q = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )

    stats = layer.update_mixture_pi(q)
    expected = torch.tensor([3.0, 2.0, 1.0, 1.0]) / 7.0

    assert torch.allclose(layer.prototype_pi, expected, atol=1e-6)
    assert torch.allclose(layer.prototype_pi.sum(), torch.tensor(1.0), atol=1e-6)
    assert stats["pi_effective_components"] > 1.0

    cfg_smooth = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        dirichlet_alpha=10.0,
        pi_update_momentum=0.0,
    )
    smooth_model = FullModel(cfg_smooth, TinyBackbone(cfg_smooth.in_channels, cfg_smooth.hidden_dim))
    smooth_layer = smooth_model.routing_layers[0]
    smooth_layer.update_mixture_pi(q)

    uniform = torch.full((4,), 0.25)
    assert (smooth_layer.prototype_pi - uniform).abs().max() < (expected - uniform).abs().max()


def test_mixture_pi_updates_for_grad_mode_and_uses_sparse_source():
    cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        pi_update_source="sparse",
        pi_update_momentum=0.0,
        pi_warmup_epochs=0,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data(num_nodes=14))
    before = model.routing_layers[0].prototype_pi.detach().clone()

    stats = model.update_prototypes_from_output(out, epoch=0)

    assert not torch.allclose(before, model.routing_layers[0].prototype_pi)
    assert stats["ema_update_delta"] == 0.0
    assert "pi_entropy" in stats


def test_dirichlet_pi_warmup_and_interval_gate_updates():
    cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        pi_update_source="dense",
        pi_update_momentum=0.0,
        pi_warmup_epochs=2,
        pi_update_interval=2,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data(num_nodes=14))
    before = model.routing_layers[0].prototype_pi.detach().clone()

    model.update_prototypes_from_output(out, epoch=1)
    after_warmup_skip = model.routing_layers[0].prototype_pi.detach().clone()
    model.update_prototypes_from_output(out, epoch=3)
    after_interval_skip = model.routing_layers[0].prototype_pi.detach().clone()
    model.update_prototypes_from_output(out, epoch=4)
    after_update = model.routing_layers[0].prototype_pi.detach().clone()

    assert torch.allclose(before, after_warmup_skip)
    assert torch.allclose(before, after_interval_skip)
    assert not torch.allclose(before, after_update)


def test_dirichlet_pi_dense_and_sparse_sources_are_distinct():
    dense_q = torch.full((4, 4), 0.25)
    sparse_q = torch.zeros(4, 4)
    sparse_q[:, 0] = 1.0

    dense_cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        pi_update_source="dense",
        pi_update_momentum=0.0,
        pi_warmup_epochs=0,
    )
    dense_model = FullModel(dense_cfg, TinyBackbone(4, 8))
    dense_model.update_prototypes_from_output(
        {"assign": dense_q, "assign_sparse": sparse_q}, epoch=0
    )

    sparse_cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        pi_update_source="sparse",
        pi_update_momentum=0.0,
        pi_warmup_epochs=0,
    )
    sparse_model = FullModel(sparse_cfg, TinyBackbone(4, 8))
    sparse_model.update_prototypes_from_output(
        {"assign": dense_q, "assign_sparse": sparse_q}, epoch=0
    )

    assert torch.allclose(dense_model.routing_layers[0].prototype_pi, torch.full((4,), 0.25))
    assert sparse_model.routing_layers[0].prototype_pi[0] > sparse_model.routing_layers[0].prototype_pi[1]


def test_invalid_pi_update_source_raises_value_error():
    cfg = make_cfg("grad", use_mixture_pi=True, use_dirichlet_pi=True, pi_update_source="hybrid")

    with pytest.raises(ValueError, match="pi_update_source"):
        FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))


def test_pi_update_momentum_reduces_update_size():
    q = torch.zeros(6, 4)
    q[:, 0] = 1.0
    fast_cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        pi_update_momentum=0.0,
    )
    slow_cfg = make_cfg(
        "grad",
        use_mixture_pi=True,
        use_dirichlet_pi=True,
        pi_update_momentum=0.99,
    )
    fast = FullModel(fast_cfg, TinyBackbone(4, 8)).routing_layers[0]
    slow = FullModel(slow_cfg, TinyBackbone(4, 8)).routing_layers[0]
    uniform = fast.prototype_pi.detach().clone()

    fast.update_mixture_pi(q)
    slow.update_mixture_pi(q)

    assert (slow.prototype_pi - uniform).norm() < (fast.prototype_pi - uniform).norm()


def test_topk_assignment_larger_than_k_raises_value_error():
    cfg = make_cfg("grad", num_prototypes=4, topk_assign=5)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))

    with pytest.raises(ValueError, match="topk_assign"):
        model(make_data())


def test_assignment_tau_one_matches_old_softmax_behavior():
    cfg = make_cfg("grad", use_topk=False, assignment_tau=1.0)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    layer = model.routing_layers[0]
    h = torch.randn(5, cfg.hidden_dim)
    p = torch.randn(cfg.num_prototypes, cfg.hidden_dim)

    assign = layer.compute_assignment(h, p)
    expected = F.softmax(layer.assigner.logits(h, p), dim=-1)

    assert torch.allclose(assign, expected, atol=1e-6)


def test_assignment_tau_must_be_positive():
    cfg = make_cfg("grad", assignment_tau=0.0)

    with pytest.raises(ValueError, match="assignment_tau"):
        FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))


def test_smaller_assignment_tau_has_lower_dense_entropy():
    h = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
    p = torch.eye(4)
    sharp = FullModel(
        make_cfg("grad", use_topk=False, assignment_tau=0.5),
        TinyBackbone(4, 8),
    ).routing_layers[0].compute_assignment(h, p)
    smooth = FullModel(
        make_cfg("grad", use_topk=False, assignment_tau=2.0),
        TinyBackbone(4, 8),
    ).routing_layers[0].compute_assignment(h, p)

    sharp_entropy = -(sharp.clamp_min(1e-12) * sharp.clamp_min(1e-12).log()).sum(dim=-1)
    smooth_entropy = -(smooth.clamp_min(1e-12) * smooth.clamp_min(1e-12).log()).sum(dim=-1)

    assert sharp_entropy.item() < smooth_entropy.item()


def test_measure_space_default_off_matches_plain_assignment():
    h = torch.randn(5, 8)
    p = torch.randn(4, 8)
    plain = FullModel(
        make_cfg("grad", use_topk=False, use_measure_space=False),
        TinyBackbone(4, 8),
    ).routing_layers[0]
    measure_off = FullModel(
        make_cfg("grad", use_topk=False, use_measure_space=False),
        TinyBackbone(4, 8),
    ).routing_layers[0]

    assert torch.allclose(
        measure_off.compute_assignment(h, p),
        plain.compute_assignment(h, p),
        atol=1e-6,
    )


def test_measure_space_identity_matches_plain_assignment():
    h = torch.randn(5, 8)
    p = torch.randn(4, 8)
    plain = FullModel(
        make_cfg("grad", use_topk=False, use_measure_space=False),
        TinyBackbone(4, 8),
    ).routing_layers[0]
    identity = FullModel(
        make_cfg(
            "grad",
            use_topk=False,
            use_measure_space=True,
            measure_transform_type="identity",
        ),
        TinyBackbone(4, 8),
    ).routing_layers[0]

    assert torch.allclose(
        identity.compute_assignment(h, p),
        plain.compute_assignment(h, p),
        atol=1e-6,
    )


def test_measure_space_qr_matrix_is_orthogonal_buffer_not_parameter():
    cfg = make_cfg(
        "grad",
        use_measure_space=True,
        measure_transform_type="frozen_qr_orthogonal",
        measure_seed=7,
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    layer = model.routing_layers[0]
    buffers = dict(layer.named_buffers())
    params = dict(layer.named_parameters())

    assert "measure_matrix" in buffers
    assert "measure_matrix" not in params
    assert layer.measure_matrix.shape == (cfg.hidden_dim, cfg.hidden_dim)
    eye = torch.eye(cfg.hidden_dim)
    assert torch.linalg.matrix_norm(layer.measure_matrix.T @ layer.measure_matrix - eye).item() < 1e-5
    assert layer.measure_orthogonal_error.item() < 1e-5


def test_measure_space_route_only_uses_transformed_prototypes_but_original_context():
    cfg = make_cfg(
        "grad",
        use_topk=False,
        use_measure_space=True,
        measure_transform_type="frozen_qr_orthogonal",
        measure_apply_mode="route_only",
        ema_context_source="bank",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    layer = model.routing_layers[0]
    h = torch.randn(3, cfg.hidden_dim)
    p = torch.randn(cfg.num_prototypes, cfg.hidden_dim)
    r = torch.eye(cfg.hidden_dim).roll(shifts=1, dims=1)
    layer.measure_matrix.copy_(r)
    model.proto_bank.prototypes.data.copy_(p)

    out = layer(h, training=False)
    expected_q = F.softmax(h @ (p @ r).T, dim=-1)

    assert torch.allclose(out["assign"], expected_q, atol=1e-6)
    assert torch.allclose(out["global_emb"], expected_q @ p, atol=1e-6)
    assert out["proto"].shape == p.shape


@pytest.mark.parametrize("mode", ["none", "route_only", "context_only", "route_and_context"])
def test_measure_apply_modes_forward_without_nan(mode):
    cfg = make_cfg(
        "grad",
        use_measure_space=(mode != "none"),
        measure_transform_type="frozen_qr_orthogonal" if mode != "none" else "identity",
        measure_apply_mode=mode,
        ema_context_source="bank",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())

    assert torch.isfinite(out["logits"]).all()
    assert torch.isfinite(out["global_emb"]).all()


def test_illegal_measure_apply_mode_raises_value_error():
    cfg = make_cfg("grad", use_measure_space=True, measure_apply_mode="route_magic")

    with pytest.raises(ValueError, match="measure_apply_mode"):
        FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))


@pytest.mark.parametrize("mode", ["none", "route_only", "context_only", "route_and_context"])
def test_measure_identity_is_equivalent_for_all_modes(mode):
    h = torch.randn(3, 8)
    p = torch.randn(4, 8)
    plain = FullModel(
        make_cfg("grad", use_topk=False, use_measure_space=False, measure_apply_mode="none", ema_context_source="bank"),
        TinyBackbone(4, 8),
    ).routing_layers[0]
    identity = FullModel(
        make_cfg(
            "grad",
            use_topk=False,
            use_measure_space=True,
            measure_transform_type="identity",
            measure_apply_mode=mode,
            ema_context_source="bank",
        ),
        TinyBackbone(4, 8),
    ).routing_layers[0]
    plain.proto_bank.prototypes.data.copy_(p)
    identity.proto_bank.prototypes.data.copy_(p)

    plain_out = plain(h, training=False)
    identity_out = identity(h, training=False)

    assert torch.allclose(identity_out["assign"], plain_out["assign"], atol=1e-6)
    assert torch.allclose(identity_out["global_emb"], plain_out["global_emb"], atol=1e-6)


def test_measure_space_context_only_uses_original_routing_and_transformed_context():
    cfg = make_cfg(
        "grad",
        use_topk=False,
        use_measure_space=True,
        measure_transform_type="frozen_qr_orthogonal",
        measure_apply_mode="context_only",
        ema_context_source="bank",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    layer = model.routing_layers[0]
    h = torch.randn(3, cfg.hidden_dim)
    p = torch.randn(cfg.num_prototypes, cfg.hidden_dim)
    r = torch.eye(cfg.hidden_dim).roll(shifts=1, dims=1)
    layer.measure_matrix.copy_(r)
    model.proto_bank.prototypes.data.copy_(p)

    out = layer(h, training=False)
    expected_q = F.softmax(h @ p.T, dim=-1)

    assert torch.allclose(out["assign"], expected_q, atol=1e-6)
    assert torch.allclose(out["global_emb"], expected_q @ (p @ r), atol=1e-6)


def test_measure_space_route_and_context_uses_transformed_routing_and_context():
    cfg = make_cfg(
        "grad",
        use_topk=False,
        use_measure_space=True,
        measure_transform_type="frozen_qr_orthogonal",
        measure_apply_mode="route_and_context",
        ema_context_source="bank",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    layer = model.routing_layers[0]
    h = torch.randn(3, cfg.hidden_dim)
    p = torch.randn(cfg.num_prototypes, cfg.hidden_dim)
    r = torch.eye(cfg.hidden_dim).roll(shifts=1, dims=1)
    layer.measure_matrix.copy_(r)
    model.proto_bank.prototypes.data.copy_(p)

    out = layer(h, training=False)
    p_r = p @ r
    expected_q = F.softmax(h @ p_r.T, dim=-1)

    assert torch.allclose(out["assign"], expected_q, atol=1e-6)
    assert torch.allclose(out["global_emb"], expected_q @ p_r, atol=1e-6)


def test_usage_balance_loss_disabled_or_zero_lambda_keeps_zero_aux_loss():
    cfg = make_cfg("grad", use_usage_balance_loss=False, usage_balance_lambda=0.0)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    out = model(make_data())

    stats = model.compute_usage_balance_loss(out)

    assert stats["weighted_loss"].item() == 0.0


def test_usage_balance_loss_uniform_is_one_and_one_hot_is_k():
    cfg = make_cfg("grad", use_usage_balance_loss=True, usage_balance_lambda=1.0)
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    uniform = torch.full((6, cfg.num_prototypes), 1.0 / cfg.num_prototypes)
    one_hot = torch.zeros(6, cfg.num_prototypes)
    one_hot[:, 0] = 1.0

    uniform_stats = model.compute_usage_balance_loss({"assign_sparse": uniform, "assign": uniform, "logits": torch.zeros(1)})
    one_hot_stats = model.compute_usage_balance_loss({"assign_sparse": one_hot, "assign": one_hot, "logits": torch.zeros(1)})

    assert torch.allclose(uniform_stats["loss"], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(one_hot_stats["loss"], torch.tensor(float(cfg.num_prototypes)), atol=1e-6)


def test_measure_and_usage_balance_forward_backward_is_finite():
    cfg = make_cfg(
        "grad",
        use_measure_space=True,
        measure_transform_type="frozen_qr_orthogonal",
        measure_apply_mode="route_and_context",
        use_usage_balance_loss=True,
        usage_balance_lambda=1e-3,
        ema_context_source="bank",
    )
    model = FullModel(cfg, TinyBackbone(cfg.in_channels, cfg.hidden_dim))
    data = make_data()
    out = model(data)
    balance = model.compute_usage_balance_loss(out)
    loss = F.cross_entropy(out["logits"], data.y) + balance["weighted_loss"]
    loss.backward()

    assert torch.isfinite(loss)
