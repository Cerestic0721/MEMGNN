"""
losses/regularizers.py — Prototype Routing 辅助正则损失

各函数数学定义：

  balance_loss(assign)
    目的：防止 prototype 塌缩，鼓励均匀使用
    定义：L_bal = K · Σ_k f_k · p_k
          f_k = mean_i r_ik          （prototype k 的平均分配量，无梯度）
          p_k = mean_i r_ik          （同上，有梯度）
          即 Switch Transformer 风格：f 作为常数权重，p 提供梯度
    推荐 lambda：0.01

  entropy_loss(assign, direction)
    目的：控制 per-node assignment 的尖锐程度
    定义：H_i = -Σ_k r_ik log(r_ik)   （per-node 熵）
          direction="sparse" : L_ent = mean_i H_i        （最小化 → 鼓励集中）
          direction="smooth" : L_ent = -mean_i H_i       （最小化 → 鼓励均匀）
    推荐 lambda：0.01，direction="sparse"

  proto_sep_loss(proto, mode, margin)
    目的：防止 prototype 退化为同一点
    mode="cosine"  : L_sep = mean_{k≠j} max(0, cos(p_k,p_j) - margin)
    mode="ortho"   : L_sep = ||P P^T - I||_F^2 / K^2
                     鼓励 prototype 矩阵接近正交
    推荐 lambda：0.001，mode="cosine"，margin=0.1

compute_aux_losses 返回 dict，方便 train_pure 分项记录日志。
"""

import torch
import torch.nn.functional as F


def balance_loss(assign: torch.Tensor) -> torch.Tensor:
    """
    Switch Transformer 风格 balance loss。

    assign : [N, K]，soft assignment（dense 或 sparse 均可）
    返回    : scalar

    L_bal = K · Σ_k f_k · p_k
    f_k = mean_i r_ik  （detach，作为常数权重）
    p_k = mean_i r_ik  （保留梯度）

    相比直接最小化 usage 方差，这种形式梯度更稳定：
    f 提供"哪个 prototype 被过度使用"的信号，p 提供梯度方向。
    """
    K     = assign.size(-1)
    usage = assign.mean(dim=0)                          # [K]，有梯度
    return K * (usage.detach() * usage).sum()


def entropy_loss(assign: torch.Tensor,
                 direction: str = "sparse") -> torch.Tensor:
    """
    Per-node assignment 熵正则。

    assign    : [N, K]，dense soft assignment（值域 (0,1)，行和为 1）
    direction : "sparse" → 最小化熵（鼓励集中/稀疏分配）
                "smooth" → 最大化熵（鼓励均匀分配）
    返回       : scalar（始终为非负，最小化方向由 direction 决定）

    H_i = -Σ_k r_ik log(r_ik + ε)
    direction="sparse": L = mean_i H_i
    direction="smooth": L = -mean_i H_i
    """
    if direction not in ("sparse", "smooth"):
        raise ValueError(f"direction must be 'sparse' or 'smooth', got '{direction}'")

    eps = 1e-8
    per_node_entropy = -(assign * (assign + eps).log()).sum(dim=-1)  # [N]
    mean_entropy = per_node_entropy.mean()

    return mean_entropy if direction == "sparse" else -mean_entropy


def proto_sep_loss(proto: torch.Tensor,
                   mode: str = "cosine",
                   margin: float = 0.1) -> torch.Tensor:
    """
    Prototype 分离正则。

    proto  : [K, d]，prototype 向量（bank 参数 P 或聚合后的 proto_context）
    mode   : "cosine"  → hinge on cosine similarity
             "ortho"   → Frobenius norm of (P P^T - I)
    margin : cosine 模式下的相似度上限（仅 mode="cosine" 时生效）
    返回    : scalar

    cosine 模式：
      L_sep = mean_{k≠j} max(0, cos(p_k, p_j) - margin)

    ortho 模式：
      P_n = row-normalized P，[K, d]
      L_sep = ||P_n P_n^T - I_K||_F^2 / K^2
      鼓励 prototype 矩阵接近正交（K ≤ d 时有意义）
    """
    if mode not in ("cosine", "ortho"):
        raise ValueError(f"mode must be 'cosine' or 'ortho', got '{mode}'")

    K = proto.size(0)

    if mode == "cosine":
        p_norm = F.normalize(proto, dim=-1)              # [K, d]
        sim    = p_norm @ p_norm.T                       # [K, K]
        eye    = torch.eye(K, device=proto.device)
        loss   = F.relu(sim - margin) * (1.0 - eye)
        return loss.sum() / (K * (K - 1) + 1e-8)

    else:  # ortho
        p_norm = F.normalize(proto, dim=-1)              # [K, d]
        gram   = p_norm @ p_norm.T                       # [K, K]
        eye    = torch.eye(K, device=proto.device)
        diff   = gram - eye
        return (diff * diff).sum() / (K * K)


def compute_aux_losses(model_out: dict, cfg) -> dict:
    """
    根据 cfg 开关计算所有辅助损失，返回 dict 方便分项记录。

    model_out : FullModel.forward() 的返回 dict
    cfg       : ModelConfig

    返回 dict：
      {
        "total":   scalar，所有加权损失之和（直接加到 task loss 上）
        "balance": scalar | None
        "entropy": scalar | None
        "sep":     scalar | None
      }
    """
    zero   = model_out["logits"].new_zeros(1).squeeze()
    result = {"total": zero, "balance": None, "entropy": None, "sep": None}

    assign = model_out.get("assign")
    proto  = model_out.get("proto")

    if assign is None:
        return result   # baseline mode，无 prototype

    if cfg.use_balance_loss:
        val = cfg.lambda_balance * balance_loss(assign)
        result["balance"] = val
        result["total"]   = result["total"] + val

    if cfg.use_entropy_loss:
        val = cfg.lambda_entropy * entropy_loss(assign, cfg.entropy_direction)
        result["entropy"] = val
        result["total"]   = result["total"] + val

    if cfg.use_proto_sep and proto is not None:
        val = cfg.lambda_sep * proto_sep_loss(
            proto, cfg.proto_sep_mode, cfg.proto_sep_margin
        )
        result["sep"]   = val
        result["total"] = result["total"] + val

    return result
