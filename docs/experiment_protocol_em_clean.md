# EM-clean Experiment Protocol

This clean GitHub copy keeps the model/configuration implementation for the current EM-clean prototype-routing framework. It does not include legacy `scripts/` runners. Large-scale runners should be recreated in the new repository before use.

## Mainline

```text
X, A
-> GNN local encoding H
-> q_dense = softmax(sim(H, P) / assignment_tau + lambda_pi * log(pi))
-> q_sparse = TopKNormalize(q_dense)
-> q_M = stop_gradient(q_sparse)
-> C = q_M @ P
-> Z = residual_fuse(H, C)
-> logits = classifier(Z)
-> P <- EMA(H, q_M)
-> pi <- DirichletSmoothedCount(q_M)
```

Main defaults:

```text
backbone_type=gcnii_plain
use_prototype_router=true
proto_stage_mode=current
use_proto_pre_encode=false
use_proto_post_decode=false
use_router_gate_fusion=false
em_mode=true
proto_update=ema
em_detach_q_in_m_step=true
proto_init_mode=default
num_prototypes=64
use_topk=true
assignment_tau=1.0
use_mixture_pi=true
use_dirichlet_pi=true
lambda_pi=0.05
pi_update_source=sparse
pi_warmup_epochs=50
pi_update_interval=5
pi_update_momentum=0.99
ema_beta=0.03
ema_update_freq=1
ema_update_stage=current
use_usage_balance_loss=true
usage_balance_lambda=5e-4
usage_balance_detach=true
use_e_step_kl_loss=false
use_proto_orthogonal_constraint=false
use_proto_orthogonal_regularizer=false
use_measure_space=false
```

## Mechanisms Kept Off By Default

- pre-encode / post-decode
- router gate
- measure-space routing
- KL loss
- prototype orthogonal regularizer
- post-EMA orthogonal constraint
- gaussian-scaled or QR prototype initialization

KL remains an optional ablation switch. It should use non-detached dense `q`; the M-step still uses detached sparse `q_M`.

## Runner Note

The source workspace previously used `scripts/run_frozen_em_clean_experiments.py`. This clean copy intentionally does not include `scripts/`. Recreate a new large-scale runner in this repository when experiments are ready.

## Verification

```powershell
python -m compileall -q .
python -m pytest -q
```
