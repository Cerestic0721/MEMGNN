"""Build CMMP models from a small official backbone registry."""

from importlib import import_module

from utils.config import ModelConfig
from .full_model import FullModel


_BACKBONE_REGISTRY = {
    "tuned_gcn": ("models.backbones.tuned_gcn", "TunedGCNBackbone"),
    "gcnii_plain": ("models.backbones.gcnii_plain_backbone", "GCNIIPlainBackbone"),
}


def _load_backbone_class(backbone_type: str):
    module_name, class_name = _BACKBONE_REGISTRY[backbone_type]
    module = import_module(module_name)
    return getattr(module, class_name)


def build_model(cfg: ModelConfig) -> FullModel:
    btype = cfg.backbone_type.lower()
    if btype not in _BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown backbone_type '{btype}'. "
            f"Available: {list(_BACKBONE_REGISTRY.keys())}"
        )

    BackboneCls = _load_backbone_class(btype)
    if btype == "gcnii_plain":
        backbone = BackboneCls(
            in_channels=cfg.in_channels,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            gcnii_alpha=cfg.gcnii_alpha,
            gcnii_theta=cfg.gcnii_theta,
            gcnii_shared_weights=cfg.gcnii_shared_weights,
        )
    else:
        backbone = BackboneCls(
            in_channels=cfg.in_channels,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        )

    return FullModel(cfg, backbone)
