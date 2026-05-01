# Experiments

This clean GitHub copy does not include the legacy `scripts/` directory or one-off pilot runners.
Large-scale runners are rebuilt here under `experiments/`.

Recommended entrypoint:

```powershell
python experiments/run_em_clean_sweep.py --group main --datasets Cora Citeseer Pubmed --seeds 0 1 2 3 4
```

Useful checks:

```powershell
python experiments/run_em_clean_sweep.py --group main --datasets Cora --seeds 0 1 --dry-run --output-dir results/test_dry_run
python experiments/run_em_clean_sweep.py --group main --datasets Cora --seeds 0 --epochs 2 --max-runs 2 --output-dir results/test_pilot
```

The runner writes `config_plan.csv`, `per_run.csv`, `summary.csv`, logs, and per-run config snapshots under the selected output directory.
