"""losses/__init__.py"""
from .task_loss    import node_classification_loss
from .regularizers import (
    balance_loss,
    entropy_loss,
    proto_sep_loss,
    compute_aux_losses,
)

__all__ = [
    "node_classification_loss",
    "balance_loss",
    "entropy_loss",
    "proto_sep_loss",
    "compute_aux_losses",
]
