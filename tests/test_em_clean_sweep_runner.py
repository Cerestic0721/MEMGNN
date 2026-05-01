import csv
from pathlib import Path


def read_rows(path: Path):
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_dry_run_writes_config_plan(tmp_path):
    from experiments.run_em_clean_sweep import main

    out = tmp_path / "dry"
    rc = main(
        [
            "--group",
            "main",
            "--datasets",
            "Cora",
            "--seeds",
            "0",
            "--dry-run",
            "--output-dir",
            str(out),
        ]
    )

    assert rc == 0
    rows = read_rows(out / "config_plan.csv")
    assert {row["variant"] for row in rows} == {"baseline", "em_clean"}


def test_exp_name_and_run_id_are_unique():
    from experiments.run_em_clean_sweep import build_plan

    rows = build_plan(group="all", datasets=["Cora"], seeds=[0, 1], epochs=500)
    exp_names = [row["exp_name"] for row in rows]
    run_ids = [row["run_id"] for row in rows]

    assert len(exp_names) == len(set(exp_names))
    assert len(run_ids) == len(set(run_ids))


def test_group_main_generates_baseline_and_em_clean():
    from experiments.run_em_clean_sweep import build_plan

    rows = build_plan(group="main", datasets=["Cora"], seeds=[0], epochs=500)

    assert [row["variant"] for row in rows] == ["baseline", "em_clean"]
    assert rows[0]["use_prototype_router"] == "false"
    assert rows[1]["em_mode"] == "true"


def test_group_mechanism_contains_required_ablations():
    from experiments.run_em_clean_sweep import build_plan

    rows = build_plan(group="mechanism", datasets=["Cora"], seeds=[0], epochs=500)
    variants = {row["variant"] for row in rows}

    assert {"no_pi", "no_dirichlet", "no_topk"}.issubset(variants)


def test_resume_skips_completed_runs(tmp_path):
    from experiments.run_em_clean_sweep import main

    out = tmp_path / "resume"
    out.mkdir()
    (out / "per_run.csv").write_text(
        "run_id,status\nmain_cora_baseline_seed0,completed\n",
        encoding="utf-8",
    )

    rc = main(
        [
            "--group",
            "main",
            "--datasets",
            "Cora",
            "--seeds",
            "0",
            "--dry-run",
            "--resume",
            "--output-dir",
            str(out),
        ]
    )

    assert rc == 0
    rows = read_rows(out / "config_plan.csv")
    assert [row["run_id"] for row in rows] == ["main_cora_em_clean_seed0"]


def test_max_runs_limits_plan(tmp_path):
    from experiments.run_em_clean_sweep import main

    out = tmp_path / "limited"
    rc = main(
        [
            "--group",
            "capacity",
            "--datasets",
            "Cora",
            "--seeds",
            "0",
            "--max-runs",
            "2",
            "--dry-run",
            "--output-dir",
            str(out),
        ]
    )

    assert rc == 0
    rows = read_rows(out / "config_plan.csv")
    assert len(rows) == 2
