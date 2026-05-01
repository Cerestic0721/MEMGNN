"""Training entrypoint for backbone and optional prototype-routing runs."""

import json
import os
import random
import sys

data_root    = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(data_root)
for p in (data_root, project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn.functional as F

from args import parse_args
from utils.config import build_configs
from models       import build_model
from losses       import node_classification_loss, compute_aux_losses

from utils            import EarlyStopping


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch without changing training semantics."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _to_float(value) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


class MetricTracker:
    """Track loss- and accuracy-selected metrics alongside EarlyStopping."""

    def __init__(self):
        self.best_val_loss = float("inf")
        self.test_at_min_val_loss = 0.0
        self.best_val_acc = 0.0
        self.test_at_best_val_acc = 0.0
        self.best_test_seen = 0.0
        self.epoch_of_min_val_loss = -1
        self.epoch_of_best_val_acc = -1
        self.epoch_of_best_test_seen = -1
        self.first_train_loss = None
        self.current_train_loss = None
        self.current_val_loss = None
        self.current_val_acc = None
        self.current_test_acc = None
        self.nan_seen = False

    def update(self, epoch, train_loss, val_loss, val_acc, test_acc) -> None:
        train_loss = _to_float(train_loss)
        val_loss = _to_float(val_loss)
        val_acc = _to_float(val_acc)
        test_acc = _to_float(test_acc)

        if self.first_train_loss is None:
            self.first_train_loss = train_loss
        self.current_train_loss = train_loss
        self.current_val_loss = val_loss
        self.current_val_acc = val_acc
        self.current_test_acc = test_acc

        values = (train_loss, val_loss, val_acc, test_acc)
        self.nan_seen = self.nan_seen or any(np.isnan(v) for v in values)

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.test_at_min_val_loss = test_acc
            self.epoch_of_min_val_loss = epoch

        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.test_at_best_val_acc = test_acc
            self.epoch_of_best_val_acc = epoch

        if test_acc > self.best_test_seen:
            self.best_test_seen = test_acc
            self.epoch_of_best_test_seen = epoch

    def to_dict(self) -> dict:
        loss_decreased = None
        if self.first_train_loss is not None and self.current_train_loss is not None:
            loss_decreased = self.current_train_loss < self.first_train_loss
        return {
            "current_train_loss": self.current_train_loss,
            "current_val_loss": self.current_val_loss,
            "current_val_acc": self.current_val_acc,
            "current_test_acc": self.current_test_acc,
            "best_val_loss": self.best_val_loss,
            "test_at_min_val_loss": self.test_at_min_val_loss,
            "best_val_acc": self.best_val_acc,
            "test_at_best_val_acc": self.test_at_best_val_acc,
            "best_test_seen": self.best_test_seen,
            "epoch_of_min_val_loss": self.epoch_of_min_val_loss,
            "epoch_of_best_val_acc": self.epoch_of_best_val_acc,
            "epoch_of_best_test_seen": self.epoch_of_best_test_seen,
            "nan_seen": self.nan_seen,
            "loss_decreased": loss_decreased,
        }


def infer_exp_name(args) -> str:
    prefix = "S-" if args.num_epochs <= 20 else ""
    layer = f"G{args.num_layers}"
    if not args.use_prototype_router:
        return f"{prefix}{layer}-B"

    if args.fusion_type == "residual":
        gamma = args.residual_gamma
        gamma_label = "learned" if gamma is None else str(gamma).replace(".", "")
        if args.num_epochs > 20 and args.topk_assign == 4 and gamma == 0.1:
            return "D1"
        if args.num_epochs > 20 and args.topk_assign == 8 and gamma == 0.05:
            return "D2"
        if args.num_epochs > 20 and args.topk_assign == 8 and gamma == 0.2:
            return "D3"
        return f"{prefix}{layer}-P-res{gamma_label}"

    if args.num_epochs > 20 and args.fusion_type == "gate":
        return "D4"
    return f"{prefix}{layer}-P-{args.fusion_type}"


def save_experiment_result(
    args,
    tracker: MetricTracker,
    notes: str,
    results_dir: str = None,
    exp_name: str = None,
) -> str:
    exp_name = exp_name or infer_exp_name(args)
    results_dir = results_dir or os.path.join(data_root, "results", "gcnii_initial")
    os.makedirs(results_dir, exist_ok=True)

    result = {
        "exp_name": exp_name,
        "dataset": args.dataset,
        "backbone_type": args.backbone_type,
        "num_layers": args.num_layers,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "use_prototype_router": args.use_prototype_router,
        "num_prototypes": args.num_prototypes,
        "topk_assign": args.topk_assign,
        "fusion_type": args.fusion_type,
        "residual_gamma": args.residual_gamma,
        "use_balance_loss": args.use_balance_loss,
        "use_entropy_loss": args.use_entropy_loss,
        "use_proto_sep": args.use_proto_sep,
        "notes": notes,
    }
    result.update(tracker.to_dict())

    path = os.path.join(results_dir, f"{exp_name}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


# ---------------------------------------------------------------------------
# 鍗?epoch 璁粌锛岃繑鍥炲悇椤?loss 鐨勬暟鍊硷紙鐢ㄤ簬鏃ュ織锛?# ---------------------------------------------------------------------------
def train_a_epoch(model, optimizer, data, train_mask, label, model_cfg, epoch: int = 0):
    model.train()
    if hasattr(model, "set_epoch"):
        model.set_epoch(epoch)
    optimizer.zero_grad()

    out       = model(data)
    task_loss = node_classification_loss(out["logits"], label, train_mask)

    # 杈呭姪姝ｅ垯锛堣繑鍥?dict锛屽悇椤圭嫭绔嬶級
    aux       = compute_aux_losses(out, model_cfg)
    loss      = task_loss + aux["total"]
    if hasattr(model, "compute_em_auxiliary_losses"):
        em_aux = model.compute_em_auxiliary_losses(out)
        loss = loss + em_aux["weighted_loss"]

    loss.backward()
    optimizer.step()
    ema_stats = {}
    if hasattr(model, "update_prototypes_from_output"):
        ema_stats = model.update_prototypes_from_output(out, epoch=epoch)

    # 杩斿洖鍚勯」鏁板€硷紙detach锛屼粎鐢ㄤ簬鏃ュ織锛?
    log = {
        "task":    task_loss.item(),
        "balance": aux["balance"].item() if aux["balance"] is not None else 0.0,
        "entropy": aux["entropy"].item() if aux["entropy"] is not None else 0.0,
        "sep":     aux["sep"].item()     if aux["sep"]     is not None else 0.0,
        "total":   loss.item(),
        "ema_update_delta": ema_stats.get("ema_update_delta", 0.0),
    }
    return log


def _resolve_device(device: str) -> torch.device:
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print(f">>> requested device={device}, but CUDA is unavailable; falling back to cpu")
        return torch.device("cpu")
    return torch.device(device)


# ---------------------------------------------------------------------------
# 璇勪及
# ---------------------------------------------------------------------------
@torch.no_grad()
def test(model, data, train_mask, val_mask, test_mask, label):
    model.eval()
    out    = model(data)
    logits = out["logits"]

    val_loss  = F.cross_entropy(logits[val_mask], label[val_mask])
    pred      = logits.argmax(dim=1)
    train_acc = pred[train_mask].eq(label[train_mask]).sum().item() / train_mask.sum().item()
    val_acc   = pred[val_mask].eq(label[val_mask]).sum().item()     / val_mask.sum().item()
    test_acc  = pred[test_mask].eq(label[test_mask]).sum().item()   / test_mask.sum().item()

    return val_loss, train_acc, val_acc, test_acc


# ---------------------------------------------------------------------------
# 涓昏缁冨嚱鏁?# ---------------------------------------------------------------------------
def train_pure(
    data,
    label,
    train_mask,
    val_mask,
    test_mask,
    proir_layers=None,
    parsed_args=None,
):
    """Deprecated proir_layers argument kept for legacy callers."""
    args = parsed_args if parsed_args is not None else parse_args()
    set_seed(args.seed)
    if proir_layers is not None:
        args.num_layers   = proir_layers
        args.proir_layers = proir_layers

    model_cfg, train_cfg = build_configs(args, data, label)
    device = _resolve_device(train_cfg.device)
    train_cfg.device = str(device)

    if hasattr(data, "to"):
        data = data.to(device)
    label = label.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)

    print(f"\n>>> backbone={model_cfg.backbone_type}  "
          f"hidden={model_cfg.hidden_dim}  layers={model_cfg.num_layers}  "
          f"proto={model_cfg.use_prototype_router}  "
          f"K={model_cfg.num_prototypes}  dataset={train_cfg.dataset}")
    if model_cfg.use_prototype_router:
        print(f"    assign={model_cfg.assign_type}  topk={model_cfg.use_topk}  "
              f"topk_k={model_cfg.topk_assign}  fusion={model_cfg.fusion_type}  "
              f"routing_layers={model_cfg.num_routing_layers}  "
              f"assign_drop={model_cfg.assign_dropout}")
        active_regs = []
        if model_cfg.use_balance_loss:
            active_regs.append(f"balance(位={model_cfg.lambda_balance})")
        if model_cfg.use_entropy_loss:
            active_regs.append(
                f"entropy(位={model_cfg.lambda_entropy},dir={model_cfg.entropy_direction})"
            )
        if model_cfg.use_proto_sep:
            active_regs.append(
                f"sep(位={model_cfg.lambda_sep},mode={model_cfg.proto_sep_mode})"
            )
        print(f"    regularizers: {active_regs if active_regs else 'none'}")

    model     = build_model(model_cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    ckpt_path = os.path.join(
        data_root, "pure_checkpoint",
        f"{train_cfg.dataset}_{model_cfg.backbone_type}_{train_cfg.train_spilt}"
        f"_layernum{model_cfg.num_layers}.pt",
    )
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    early_stop = EarlyStopping(patience=train_cfg.patience, path=ckpt_path)

    log_interval = 50   # 姣?N epoch 鎵撳嵃涓€娆?loss 鏄庣粏
    metric_tracker = MetricTracker()

    for epoch in range(train_cfg.num_epochs):
        log = train_a_epoch(model, optimizer, data, train_mask, label, model_cfg, epoch)

        val_loss, _, val_acc, test_acc = test(
            model, data, train_mask, val_mask, test_mask, label)

        metric_tracker.update(
            epoch=epoch,
            train_loss=log["total"],
            val_loss=val_loss,
            val_acc=val_acc,
            test_acc=test_acc,
        )
        early_stop(val_loss, val_acc, test_acc, model)

        if epoch % log_interval == 0:
            parts = [f"epoch={epoch:4d}",
                     f"loss={log['total']:.4f}(task={log['task']:.4f}"]
            if log["balance"] != 0.0:
                parts.append(f"bal={log['balance']:.4f}")
            if log["entropy"] != 0.0:
                parts.append(f"ent={log['entropy']:.4f}")
            if log["sep"] != 0.0:
                parts.append(f"sep={log['sep']:.4f}")
            parts.append(")")
            parts.append(f"val_acc={val_acc:.4f}  test_acc={test_acc:.4f}")
            print("  ".join(parts))

        if early_stop.early_stop:
            print(f"Early stop at epoch {epoch}")
            break

    metric_notes = (
        f"nan={metric_tracker.nan_seen}; "
        f"loss_decreased={metric_tracker.to_dict()['loss_decreased']}"
    )
    result_path = save_experiment_result(args, metric_tracker, notes=metric_notes)
    metrics = metric_tracker.to_dict()
    print(
        "metrics: "
        f"Test@MinValLoss={metrics['test_at_min_val_loss']:.6f}  "
        f"BestValAcc={metrics['best_val_acc']:.6f}  "
        f"Test@BestValAcc={metrics['test_at_best_val_acc']:.6f}  "
        f"BestTestSeen={metrics['best_test_seen']:.6f}"
    )
    print(f"result_file={result_path}")

    del model
    del optimizer
    return early_stop.best_test_acc


if __name__ == "__main__":
    raise SystemExit(
        "train_pure.py exposes train_pure(data, label, train_mask, val_mask, "
        "test_mask). For built-in local Planetoid datasets, use "
        "scripts/train_dataset.py instead."
    )

