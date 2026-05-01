"""Clean EM-clean sweep runner for the migration repository.

The runner intentionally avoids the archived legacy scripts. It builds a
reproducible config plan, optionally executes runs through train_pure.py, and
keeps failed runs in per_run.csv instead of stopping the whole sweep.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from args import parse_args as parse_train_args  # noqa: E402
from train_pure import train_pure  # noqa: E402
from utils.data import load_dataset  # noqa: E402


DATASET_LABELS = {
    "cora": "Cora",
    "citeseer": "Citeseer",
    "pubmed": "Pubmed",
}

GROUPS = ("main", "mechanism", "capacity", "pruning", "all")

BASE_FIELDS = [
    "run_id",
    "exp_name",
    "group",
    "variant",
    "dataset",
    "seed",
    "status",
    "error_message",
    "epochs",
    "device",
    "backbone_type",
    "num_layers",
    "hidden_dim",
    "dropout",
    "lr",
    "weight_decay",
    "gcnii_alpha",
    "gcnii_theta",
    "gcnii_shared_weights",
    "use_prototype_router",
    "proto_stage_mode",
    "num_prototypes",
    "proto_update",
    "proto_init_mode",
    "proto_init_gain",
    "use_topk",
    "topk_assign",
    "assignment_tau",
    "fusion_type",
    "residual_gamma",
    "em_mode",
    "em_detach_q_in_m_step",
    "ema_beta",
    "ema_update_freq",
    "ema_update_stage",
    "use_mixture_pi",
    "use_dirichlet_pi",
    "lambda_pi",
    "pi_update_source",
    "pi_warmup_epochs",
    "pi_update_interval",
    "pi_update_momentum",
    "use_usage_balance_loss",
    "usage_balance_lambda",
    "usage_balance_detach",
    "use_e_step_kl_loss",
    "e_step_kl_lambda",
    "e_step_kl_stage",
    "e_step_kl_use_sparse_q",
    "e_step_kl_detach_pi",
    "use_proto_orthogonal_constraint",
    "use_proto_orthogonal_regularizer",
    "pruning_method",
    "keep_num",
    "test_acc_at_best_val",
]


def _str(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _dataset_label(dataset: str) -> str:
    key = dataset.lower()
    if key not in DATASET_LABELS:
        raise ValueError(f"Unknown dataset {dataset!r}; expected Cora, Citeseer, or Pubmed")
    return DATASET_LABELS[key]


def _base_row(group: str, variant: str, dataset: str, seed: int, epochs: int) -> dict:
    dataset_label = _dataset_label(dataset)
    dataset_key = dataset_label.lower()
    run_id = f"{group}_{dataset_key}_{variant}_seed{seed}"
    row = {
        "run_id": run_id,
        "exp_name": f"{group}-{dataset_label}-{variant}-seed{seed}",
        "group": group,
        "variant": variant,
        "dataset": dataset_label,
        "seed": seed,
        "status": "planned",
        "error_message": "",
        "epochs": epochs,
        "device": "cuda",
        "backbone_type": "gcnii_plain",
        "num_layers": 16,
        "hidden_dim": 512,
        "dropout": 0.7,
        "lr": 0.001,
        "weight_decay": 5e-4,
        "gcnii_alpha": 0.2,
        "gcnii_theta": 1.0,
        "gcnii_shared_weights": True,
        "use_prototype_router": True,
        "proto_stage_mode": "current",
        "num_prototypes": 64,
        "proto_update": "ema",
        "proto_init_mode": "default",
        "proto_init_gain": 1.0,
        "use_topk": True,
        "topk_assign": 4,
        "assignment_tau": 1.0,
        "fusion_type": "residual",
        "residual_gamma": 0.02,
        "em_mode": True,
        "em_detach_q_in_m_step": True,
        "ema_beta": 0.03,
        "ema_update_freq": 1,
        "ema_update_stage": "current",
        "use_mixture_pi": True,
        "use_dirichlet_pi": True,
        "lambda_pi": 0.05,
        "pi_update_source": "sparse",
        "pi_warmup_epochs": 50,
        "pi_update_interval": 5,
        "pi_update_momentum": 0.99,
        "use_usage_balance_loss": True,
        "usage_balance_lambda": 5e-4,
        "usage_balance_detach": True,
        "use_e_step_kl_loss": False,
        "e_step_kl_lambda": 0.0,
        "e_step_kl_stage": "current",
        "e_step_kl_use_sparse_q": False,
        "e_step_kl_detach_pi": True,
        "use_proto_orthogonal_constraint": False,
        "use_proto_orthogonal_regularizer": False,
        "pruning_method": "",
        "keep_num": "",
        "test_acc_at_best_val": "",
    }
    return row


def _baseline_row(dataset: str, seed: int, epochs: int) -> dict:
    row = _base_row("main", "baseline", dataset, seed, epochs)
    row.update(
        {
            "use_prototype_router": False,
            "em_mode": False,
            "em_detach_q_in_m_step": False,
            "proto_update": "grad",
            "use_mixture_pi": False,
            "use_dirichlet_pi": False,
            "lambda_pi": 0.0,
            "use_usage_balance_loss": False,
            "usage_balance_lambda": 0.0,
            "usage_balance_detach": False,
        }
    )
    return row


def _main_rows(dataset: str, seed: int, epochs: int) -> list[dict]:
    return [
        _baseline_row(dataset, seed, epochs),
        _base_row("main", "em_clean", dataset, seed, epochs),
    ]


def _mechanism_rows(dataset: str, seed: int, epochs: int) -> list[dict]:
    rows = []
    variants = [
        "em_clean_full",
        "no_pi",
        "no_dirichlet",
        "no_topk",
        "no_usage_balance",
    ]
    for variant in variants:
        row = _base_row("mechanism", variant, dataset, seed, epochs)
        if variant == "no_pi":
            row.update({"use_mixture_pi": False, "use_dirichlet_pi": False, "lambda_pi": 0.0})
        elif variant == "no_dirichlet":
            row.update({"use_dirichlet_pi": False})
        elif variant == "no_topk":
            row.update({"use_topk": False})
        elif variant == "no_usage_balance":
            row.update(
                {
                    "use_usage_balance_loss": False,
                    "usage_balance_lambda": 0.0,
                    "usage_balance_detach": False,
                }
            )
        rows.append(row)
    return rows


def _capacity_rows(dataset: str, seed: int, epochs: int) -> list[dict]:
    specs = [
        ("K16_topk4", 16, 4),
        ("K32_topk4", 32, 4),
        ("K64_topk8", 64, 8),
        ("K128_topk8", 128, 8),
    ]
    rows = []
    for variant, k, topk in specs:
        row = _base_row("capacity", variant, dataset, seed, epochs)
        row.update({"num_prototypes": k, "topk_assign": topk})
        rows.append(row)
    return rows


def _pruning_rows(dataset: str, seed: int, epochs: int) -> list[dict]:
    rows = []
    for method in ("usage", "random"):
        for keep_num in (32, 24, 16):
            variant = f"em_clean_pruning_candidates_{method}_keep{keep_num}"
            row = _base_row("pruning", variant, dataset, seed, epochs)
            row.update({"pruning_method": method, "keep_num": keep_num})
            rows.append(row)
    return rows


def build_plan(group: str, datasets: Iterable[str], seeds: Iterable[int], epochs: int) -> list[dict]:
    if group not in GROUPS:
        raise ValueError(f"Unknown group {group!r}; expected one of {GROUPS}")

    selected = ("main", "mechanism", "capacity", "pruning") if group == "all" else (group,)
    rows: list[dict] = []
    for dataset in datasets:
        for seed in seeds:
            for selected_group in selected:
                if selected_group == "main":
                    rows.extend(_main_rows(dataset, int(seed), epochs))
                elif selected_group == "mechanism":
                    rows.extend(_mechanism_rows(dataset, int(seed), epochs))
                elif selected_group == "capacity":
                    rows.extend(_capacity_rows(dataset, int(seed), epochs))
                elif selected_group == "pruning":
                    rows.extend(_pruning_rows(dataset, int(seed), epochs))
    return [{key: _str(row.get(key, "")) for key in BASE_FIELDS} for row in rows]


def _read_completed_run_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {
            row.get("run_id", "")
            for row in csv.DictReader(handle)
            if row.get("status") == "completed"
        }


def _write_csv(path: Path, rows: list[dict], fields: list[str] = BASE_FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _append_csv(path: Path, row: dict, fields: list[str] = BASE_FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def _row_to_train_argv(row: dict) -> list[str]:
    argv = [
        "--dataset",
        row["dataset"].lower(),
        "--device",
        row["device"],
        "--seed",
        row["seed"],
        "--num_epochs",
        row["epochs"],
        "--backbone_type",
        row["backbone_type"],
        "--num_layers",
        row["num_layers"],
        "--hidden_dim",
        row["hidden_dim"],
        "--dropout",
        row["dropout"],
        "--lr",
        row["lr"],
        "--weight_decay",
        row["weight_decay"],
        "--gcnii_alpha",
        row["gcnii_alpha"],
        "--gcnii_theta",
        row["gcnii_theta"],
        "--gcnii_shared_weights",
        row["gcnii_shared_weights"],
        "--use_prototype_router",
        row["use_prototype_router"],
        "--num_prototypes",
        row["num_prototypes"],
        "--proto_update",
        row["proto_update"],
        "--proto_init_mode",
        row["proto_init_mode"],
        "--proto_init_gain",
        row["proto_init_gain"],
        "--use_topk",
        row["use_topk"],
        "--topk_assign",
        row["topk_assign"],
        "--assignment_tau",
        row["assignment_tau"],
        "--fusion_type",
        row["fusion_type"],
        "--residual_gamma",
        row["residual_gamma"],
        "--em_mode",
        row["em_mode"],
        "--em_detach_q_in_m_step",
        row["em_detach_q_in_m_step"],
        "--ema_beta",
        row["ema_beta"],
        "--ema_update_freq",
        row["ema_update_freq"],
        "--ema_update_stage",
        row["ema_update_stage"],
        "--use_mixture_pi",
        row["use_mixture_pi"],
        "--use_dirichlet_pi",
        row["use_dirichlet_pi"],
        "--lambda_pi",
        row["lambda_pi"],
        "--pi_update_source",
        row["pi_update_source"],
        "--pi_warmup_epochs",
        row["pi_warmup_epochs"],
        "--pi_update_interval",
        row["pi_update_interval"],
        "--pi_update_momentum",
        row["pi_update_momentum"],
        "--use_usage_balance_loss",
        row["use_usage_balance_loss"],
        "--usage_balance_lambda",
        row["usage_balance_lambda"],
        "--usage_balance_detach",
        row["usage_balance_detach"],
        "--use_e_step_kl_loss",
        row["use_e_step_kl_loss"],
        "--e_step_kl_lambda",
        row["e_step_kl_lambda"],
        "--e_step_kl_stage",
        row["e_step_kl_stage"],
        "--e_step_kl_use_sparse_q",
        row["e_step_kl_use_sparse_q"],
        "--e_step_kl_detach_pi",
        row["e_step_kl_detach_pi"],
        "--use_proto_orthogonal_constraint",
        row["use_proto_orthogonal_constraint"],
        "--use_proto_orthogonal_regularizer",
        row["use_proto_orthogonal_regularizer"],
    ]
    return argv


def _run_training(row: dict, output_dir: Path) -> dict:
    result = dict(row)
    if row["group"] == "pruning":
        result.update(
            {
                "status": "skipped",
                "error_message": "pruning group currently generates candidates only; no clean pruning executor is implemented",
            }
        )
        return result

    config_path = output_dir / "configs" / f"{row['run_id']}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    log_path = output_dir / "logs" / f"{row['run_id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        args = parse_train_args(_row_to_train_argv(row))
        with log_path.open("w", encoding="utf-8") as log_handle:
            with redirect_stdout(log_handle), redirect_stderr(log_handle):
                bundle = load_dataset(args.dataset)
                score = train_pure(
                    bundle.data,
                    bundle.label,
                    bundle.train_mask,
                    bundle.val_mask,
                    bundle.test_mask,
                    parsed_args=args,
                )
        result.update(
            {
                "status": "completed",
                "error_message": "",
                "test_acc_at_best_val": f"{float(score):.10f}",
            }
        )
    except Exception as exc:  # pragma: no cover - exercised by local data absence
        result.update(
            {
                "status": "failed",
                "error_message": f"{type(exc).__name__}: {exc}",
                "test_acc_at_best_val": "",
            }
        )
        with log_path.open("a", encoding="utf-8") as log_handle:
            log_handle.write("\n=== runner exception ===\n")
            log_handle.write(traceback.format_exc())
    return result


def _write_summary(per_run_path: Path, summary_path: Path) -> None:
    if not per_run_path.exists():
        _write_csv(summary_path, [], ["group", "dataset", "variant", "n", "mean_test_acc", "std_test_acc"])
        return
    buckets: dict[tuple[str, str, str], list[float]] = {}
    with per_run_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "completed" or not row.get("test_acc_at_best_val"):
                continue
            key = (row["group"], row["dataset"], row["variant"])
            buckets.setdefault(key, []).append(float(row["test_acc_at_best_val"]))

    rows = []
    for (group, dataset, variant), values in sorted(buckets.items()):
        rows.append(
            {
                "group": group,
                "dataset": dataset,
                "variant": variant,
                "n": len(values),
                "mean_test_acc": f"{mean(values):.10f}",
                "std_test_acc": f"{stdev(values):.10f}" if len(values) > 1 else "0.0000000000",
            }
        )
    _write_csv(summary_path, rows, ["group", "dataset", "variant", "n", "mean_test_acc", "std_test_acc"])


def _default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return REPO_ROOT / "results" / f"em_clean_{stamp}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="main")
    parser.add_argument("--datasets", nargs="+", default=["Cora"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=500)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = args.output_dir or _default_output_dir()
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    for dirname in ("logs", "configs", "reports"):
        (output_dir / dirname).mkdir(exist_ok=True)

    rows = build_plan(args.group, args.datasets, args.seeds, args.epochs)
    for row in rows:
        row["device"] = args.device

    completed = _read_completed_run_ids(output_dir / "per_run.csv") if args.resume else set()
    if completed:
        rows = [row for row in rows if row["run_id"] not in completed]
    if args.max_runs is not None:
        rows = rows[: max(0, args.max_runs)]

    _write_csv(output_dir / "config_plan.csv", rows)

    if args.dry_run:
        print(f"wrote dry-run plan: {output_dir / 'config_plan.csv'} ({len(rows)} runs)")
        return 0

    per_run_path = output_dir / "per_run.csv"
    if per_run_path.exists() and args.overwrite and not args.resume:
        per_run_path.unlink()

    for row in rows:
        result = _run_training(row, output_dir)
        _append_csv(per_run_path, result)
        print(f"{result['run_id']}: {result['status']}")

    _write_summary(per_run_path, output_dir / "summary.csv")
    print(f"wrote results: {per_run_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
