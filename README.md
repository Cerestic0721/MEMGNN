# CMMP_clean GitHub Clean Version

This is a clean migration copy of CMMP_clean prepared for GitHub.

It contains the core model code, configuration objects, tests, and protocol documents for the current EM-clean prototype-routing framework. It intentionally does **not** include historical runtime artifacts or old experiment scripts.

Excluded from this clean copy:

- `archive/`
- `results/`
- `runs/`
- `checkpoints/`
- `pure_checkpoint/`
- `wandb/`
- `tensorboard/`
- `outputs/`
- legacy `scripts/`

The current core entrypoint is:

```text
train_pure.py
```

Large-scale experiment runners should be recreated in this new repository when needed, rather than migrated from old one-off pilot scripts. Historical runner protocols are kept as documentation only.

## Mainline

The recommended model line is current EM-clean:

```text
X, A
-> GNN local encoding H
-> q_dense = softmax(sim(H, P) / tau + lambda_pi * log(pi))
-> q_sparse = TopKNormalize(q_dense)
-> q_M = stop_gradient(q_sparse)
-> C = q_M @ P
-> Z = residual_fuse(H, C)
-> logits = classifier(Z)
-> P <- EMA(H, q_M)
-> pi <- DirichletSmoothedCount(q_M)
```

Encode/decode, router-gate, measure-space, orthogonal constraints, and KL remain optional code paths, but they are not part of the default mainline.

## Validate

```powershell
python -m compileall -q .
python -m pytest -q
```

New experiment runners live under `experiments/`. The main sweep runner is `experiments/run_em_clean_sweep.py`. Update `experiments/README.md` and the test suite when adding new runners.
