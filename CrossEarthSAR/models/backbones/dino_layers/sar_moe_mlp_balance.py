import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import Mlp
import sys


class SAR_MoEFFN_balance(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
        bias=True,
        num_experts: int = 6,        # E=6
        top_k: int = 1,              # K=1
        aux_loss_weight: float = 0.005,
        sar_dim: int = 3,            # 新增: SAR引导向量维度
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.aux_loss_weight = float(aux_loss_weight)
        self.sar_dim = int(sar_dim)
        self.register_buffer('last_aux_loss', torch.tensor(0.))  # 自动 .cuda()

        # 专家
        self.experts = nn.ModuleList([
            Mlp(in_features=in_features,
                hidden_features=hidden_features,
                out_features=out_features,
                act_layer=act_layer,
                drop=drop,
                bias=bias)
            for _ in range(self.num_experts)
        ])

        # 路由器 (注意：包含SAR特征拼接)
        self.router = nn.Linear(in_features + self.sar_dim, self.num_experts) # 1027, 5
        # self.router = nn.Linear(1024, self.num_experts)

        # 轻量级初始化，防初期塌陷
        with torch.no_grad():
            self.router.weight.normal_(0, 0.02)
            if self.router.bias is not None:
                self.router.bias.zero_()

    # ---------- forward ----------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        与源码保持同一套变量名，只做必要修正：
        1) 加入 SAR 引导向量（仅在 router 打分前 concat）；
        2) 用 softmax 归一 top-k 门控；
        3) 打开 aux-loss；
        其余逻辑不变。
        """
        B, N, C = x.shape
        E, K = self.num_experts, self.top_k

        # ====== SAR-Guided concat ======
        if hasattr(self, "sar_feat") and self.sar_feat is not None:
            s = self.sar_feat.unsqueeze(1).expand(-1, N, -1)   # [B, N, D_s]
            # print(s)
            # print(s.shape)
            # print(x.shape)
            # sys.exit()
            router_input = torch.cat([x, s], dim=-1)      
        else:
            router_input = x               # [B, N, C+D_s]
        # =================================

        # 1) 路由打分
        logits = self.router(router_input)                 # [B, N, E]

        # 2) 概率
        probs = logits.softmax(dim=-1)          # [B, N, E]

        # 3) 扁平
        x_flat  = x.reshape(-1, x.shape[-1])    # [B*N, C(+D_s)]
        probs_f = probs.reshape(-1, E)          # [B*N, E]

        # 4) Top-K 选择
        topk_scores, topk_indices = torch.topk(probs_f, k=K, dim=-1)  # [B*N, K]
        if K == 1:
            gates = topk_scores
        else:
            gates = topk_scores / (topk_scores.sum(dim=-1, keepdim=True) + 1e-9)

        # 5) 逐专家聚合
        out_flat = torch.zeros(B * N, C, device=x.device)  # 注意:输出维度为C(不含SAR)
        for e in range(E):
            mask_e = (topk_indices == e)  # [B*N, K]
            rows = mask_e.any(dim=1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            gates_e = (gates[rows] * mask_e[rows].float()).sum(dim=1)
            # 注意: experts 接收的仍是 [B*N, C]，要取前C维
            y_e = self.experts[e](x_flat[rows, :C])
            out_flat[rows] += y_e * gates_e.unsqueeze(1)

        out = out_flat.view(B, N, C)

        # 6) 负载均衡损失（训练阶段生效）
        if self.training and self.aux_loss_weight > 0.:
            wt_assign = torch.zeros_like(probs_f)
            wt_assign.scatter_add_(1, topk_indices, topk_scores)
            f = wt_assign.mean(dim=0)
            p = probs_f.mean(dim=0)
            aux = E * (f * p).sum()
            self.last_aux_loss = self.aux_loss_weight * aux
        else:
            self.last_aux_loss.zero_()

        # 统计
        if self.training:
            if not hasattr(self, '_moe_buf'):
                self._moe_buf = dict(iter=0, hard=None, soft=None)
            self._moe_buf['iter'] = getattr(self, '_global_step', 0)
            self._moe_buf['hard'] = torch.bincount(topk_indices[:, 0], minlength=E).cpu()
            self._moe_buf['soft'] = wt_assign.sum(dim=0).cpu()

        return out
    # ---------- forward 结束 ----------

    def load_from_mlp(self, mlp: Mlp, noise_scale=0.0):
        """把原始 MLP 权重复制到所有专家（可选噪声）"""
        sd = mlp.state_dict()
        for expert in self.experts:
            expert.load_state_dict(sd)
            if noise_scale > 0:
                for p in expert.parameters():
                    p.data.add_(torch.randn_like(p) * noise_scale)
