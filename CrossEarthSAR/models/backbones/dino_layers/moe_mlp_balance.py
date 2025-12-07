import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import Mlp
import sys

class MoEFFN_balance(nn.Module):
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
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.aux_loss_weight = float(aux_loss_weight)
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

        # 路由器
        self.router = nn.Linear(in_features, self.num_experts)
        # 轻量级初始化，防初期塌陷
        with torch.no_grad():
            self.router.weight.normal_(0, 0.02)
            if self.router.bias is not None:
                self.router.bias.zero_()

    # ---------- 仅重写了 forward ----------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        与源码保持同一套变量名，只做必要修正：
        1) 用 softmax 归一 top-k 门控；
        2) 打开 aux-loss；
        3) 其余逻辑不变。
        """
        B, N, C = x.shape
        E, K = self.num_experts, self.top_k

        # 1) 路由打分
        logits = self.router(x)                 # [B, N, E]

        # 2) 概率
        probs = logits.softmax(dim=-1)          # [B, N, E]
        # print('probs', probs)
        # 3) 扁平
        x_flat  = x.reshape(-1, C)                 # [B*N, C]
        probs_f = probs.reshape(-1, E)             # [B*N, E]

        # 4) Top-K 选择
        topk_scores, topk_indices = torch.topk(probs_f, k=K, dim=-1)  # [B*N, K]
        # print('topk_scores', topk_scores.shape)
        # print('topk_indices', topk_indices.shape)
        # 修正：softmax 归一化（而不是手动除）
        # topk_scores = topk_scores.softmax(dim=-1)
        # 
        if K == 1:
            gates = topk_scores                      # [B*N, 1]
        else:
            gates = topk_scores / (topk_scores.sum(dim=-1, keepdim=True) + 1e-9)  # [B*N, K]
            # print('gates', gates)

        # sys.exit()
        # 5) 逐专家聚合（保持源码 for-loop，最小改动）

        # final_output = torch.zeros_like(x_flat)  # [B*N, C]

        # for i in range(E):
        #     token_indices_for_expert = torch.where(topk_indices == i)[0]  # 行号
        #     print('token_indices_for_expert.shape', token_indices_for_expert.shape)

        #     if token_indices_for_expert.numel() == 0:
        #         continue

        #     gating_values = topk_scores[token_indices_for_expert]          # [M_i, K]
        #     print('gating_values', gating_values.shape)

        #     sys.exit()

        #     mask_i = topk_indices[token_indices_for_expert] == i 
            
        #     gating_values = (gating_values * mask_i.float()).sum(dim=1)

        #     expert_output = self.experts[i](x_flat[token_indices_for_expert])
        #     # 加权回填
        #     final_output[token_indices_for_expert] += expert_output * gating_values.unsqueeze(1)

        out_flat = torch.zeros_like(x_flat) # [B*N, C] 

        for e in range(E): 
            mask_e = (topk_indices == e) # [B*N, K] 

            rows = mask_e.any(dim=1).nonzero(as_tuple=True)[0] # [M_e] 

            if rows.numel() == 0: 
                continue 
            
            gates_e = (gates[rows] * mask_e[rows].float()).sum(dim=1) # [M_e] 

            y_e = self.experts[e](x_flat[rows]) # [M_e, C] 

            out_flat[rows] += y_e * gates_e.unsqueeze(1) 

        out = out_flat.view(B, N, C)
        # out = final_output.view(B, N, C)        # 还原形状

        # 6) 负载均衡损失（训练阶段生效）
        if self.training and self.aux_loss_weight > 0.:
            # 加权「硬」分配矩阵  [B*N, E]
            wt_assign = torch.zeros_like(probs_f)
            wt_assign.scatter_add_(1, topk_indices, topk_scores)  # 把 K 列填回去
            f = wt_assign.mean(dim=0)                         # [E] 加权频率
            p = probs_f.mean(dim=0)                           # [E] 平均路由概率
            aux = E * (f * p).sum()                           # 均匀→1
            self.last_aux_loss = self.aux_loss_weight * aux
        else:
            self.last_aux_loss.zero_()
        
        # ===== 记数（每 iter 都记，但只保留最新一条）=====
        if self.training:
            if not hasattr(self, '_moe_buf'):          # 只留最新一次
                self._moe_buf = dict(iter=0, hard=None, soft=None)
            self._moe_buf['iter'] = getattr(self, '_global_step', 0)
            self._moe_buf['hard'] = torch.bincount(topk_indices[:, 0], minlength=E).cpu()
            self._moe_buf['soft'] = wt_assign.sum(dim=0).cpu()
        # =====================================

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