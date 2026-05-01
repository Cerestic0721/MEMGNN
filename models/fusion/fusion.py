"""
models/fusion/fusion.py — 局部 / 全局消息融合

支持五种 fusion_type（通过 cfg.fusion_type 控制）：

  "add"          : h_fused = h_local + h_global
                   无参数，最轻量

  "residual"     : h_fused = h_local + γ · h_global
                   γ 可学习（scalar）或固定（通过 residual_gamma 配置）
                   比 add 多一个可学习缩放，更稳定

  "concat_linear": h_fused = Linear([h_local | h_global])
                   单层线性，保持输出维度 = d

  "concat_mlp"   : h_fused = MLP([h_local | h_global])
                   两层 MLP，表达力更强

  "gate"         : α = σ(W [h_local | h_global])
                   h_fused = α ⊙ h_local + (1-α) ⊙ h_global
                   逐维门控，可学习混合比例

输入  : local_emb [N, d], global_emb [N, d]
输出  : fused_emb [N, d]
"""

import torch
import torch.nn as nn


class FusionModule(nn.Module):
    """
    参数
    ----
    hidden_dim    : d
    fusion_type   : "add" | "residual" | "concat_linear" | "concat_mlp" | "gate"
    residual_gamma: residual 模式下 γ 的初始值；
                    None → γ 作为可学习标量参数（初始化为 0.1）
                    float → γ 固定为该值，不参与梯度
    """
    def __init__(self, hidden_dim: int, fusion_type: str = "gate",
                 residual_gamma: float = None):
        super().__init__()
        self.fusion_type = fusion_type

        if fusion_type == "add":
            pass

        elif fusion_type == "residual":
            if residual_gamma is None:
                # 可学习标量，初始化为 0.1（小值保证训练初期以 local 为主）
                self.gamma = nn.Parameter(torch.tensor(0.1))
            else:
                # 固定值，注册为 buffer（不参与梯度，但随模型保存/加载）
                self.register_buffer("gamma", torch.tensor(float(residual_gamma)))

        elif fusion_type == "concat_linear":
            self.linear = nn.Linear(2 * hidden_dim, hidden_dim)

        elif fusion_type == "concat_mlp":
            self.mlp = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        elif fusion_type == "gate":
            self.gate = nn.Linear(2 * hidden_dim, hidden_dim)

        else:
            raise ValueError(
                f"fusion_type must be one of "
                f"'add' | 'residual' | 'concat_linear' | 'concat_mlp' | 'gate', "
                f"got '{fusion_type}'"
            )

    def forward(self, local_emb: torch.Tensor,
                global_emb: torch.Tensor) -> torch.Tensor:
        """
        local_emb  : [N, d]
        global_emb : [N, d]
        返回        : [N, d]
        """
        if self.fusion_type == "add":
            return local_emb + global_emb

        elif self.fusion_type == "residual":
            return local_emb + self.gamma * global_emb

        elif self.fusion_type == "concat_linear":
            return self.linear(torch.cat([local_emb, global_emb], dim=-1))

        elif self.fusion_type == "concat_mlp":
            return self.mlp(torch.cat([local_emb, global_emb], dim=-1))

        else:  # gate
            alpha = torch.sigmoid(
                self.gate(torch.cat([local_emb, global_emb], dim=-1))
            )                                                  # [N, d]
            return alpha * local_emb + (1 - alpha) * global_emb
