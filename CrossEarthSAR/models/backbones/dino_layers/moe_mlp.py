import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import Mlp
import os
import datetime
import logging


class MoEFFN(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
        bias=True,
        num_experts=4,
        top_k=2,
        layer_id=None,  # 添加层标识符
        debug_expert_selection=False,  # 是否打印专家选择信息
    ):
        """
        Mixture-of-Experts FFN, compatible with DINOv2's Mlp interface.

        Args:
            in_features (int): 输入特征维度
            hidden_features (int): 隐藏层维度
            out_features (int): 输出维度
            act_layer (nn.Module): 激活函数
            drop (float): dropout 概率
            bias (bool): 是否加 bias
            num_experts (int): 专家数量
            top_k (int): 每个 token 激活多少个专家
            layer_id (int): 层标识符，用于调试打印
            debug_expert_selection (bool): 是否打印专家选择信息
        """
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.num_experts = num_experts
        self.top_k = top_k
        self.layer_id = layer_id
        self.debug_expert_selection = debug_expert_selection

        # 构建专家，每个专家就是一个独立的 Mlp
        self.experts = nn.ModuleList([
            Mlp(
                in_features=in_features,
                hidden_features=hidden_features,
                out_features=out_features,
                act_layer=act_layer,
                drop=drop,
                bias=bias,
            )
            for _ in range(num_experts)
        ])

        # 路由器：决定每个 token 走哪些专家
        self.router = nn.Linear(in_features, num_experts)
        
        # 设置日志记录器
        self._setup_logger()

    def _setup_logger(self):
        """设置日志记录器，将调试信息保存到日志文件"""
        # 创建logs目录
        log_dir = "./logs"
        os.makedirs(log_dir, exist_ok=True)
        
        # 生成日志文件名（按日期时间命名）
        now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"moe_debug_{now}.txt")
        
        # 创建logger
        self.logger = logging.getLogger(f"MoE_Layer_{self.layer_id}")
        self.logger.setLevel(logging.INFO)
        
        # 避免重复添加handler
        if not self.logger.handlers:
            # 创建文件handler
            file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
            file_handler.setLevel(logging.INFO)
            
            # 创建formatter
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(formatter)
            
            # 添加handler到logger
            self.logger.addHandler(file_handler)

    def forward(self, x):
        """
        x: [B, N, C]  (batch, token数, 通道数)
        """
        B, N, C = x.shape

        # router logits
        logits = self.router(x)  
        topk_val, topk_idx = torch.topk(logits, self.top_k, dim=-1)  # [B, N, top_k]

        # 调试打印：专家选择信息
        if self.debug_expert_selection and self.layer_id is not None:
            # 统计每个专家被选择的次数
            expert_counts = torch.zeros(self.num_experts, device=x.device)
            for i in range(self.top_k):
                expert_idx = topk_idx[..., i].reshape(-1)  # [B*N]
                for expert_id in range(self.num_experts):
                    expert_counts[expert_id] += (expert_idx == expert_id).sum().float()
            
            # 计算专家选择比例
            total_selections = expert_counts.sum().item()
            expert_ratios = expert_counts / total_selections if total_selections > 0 else expert_counts
            
            # 记录专家选择统计到日志文件
            layer_name = f"Layer_{self.layer_id}" if self.layer_id is not None else "Unknown_Layer"
            self.logger.info(f"{layer_name} - Expert Selection Statistics:")
            self.logger.info(f"  Total selections: {total_selections}")
            for expert_id in range(self.num_experts):
                self.logger.info(f"  Expert {expert_id}: {expert_counts[expert_id].item():.0f} times ({expert_ratios[expert_id].item():.3f})")
            
            # 记录前几个token的专家选择详情（用于检查是否固定）
            self.logger.info(f"  First 5 tokens expert selection:")
            for token_idx in range(min(5, B*N)):
                batch_idx = token_idx // N
                seq_idx = token_idx % N
                selected_experts = topk_idx[batch_idx, seq_idx].cpu().tolist()
                expert_weights = topk_val[batch_idx, seq_idx].cpu().tolist()
                self.logger.info(f"    Token {token_idx}: experts={selected_experts}, weights={[f'{w:.3f}' for w in expert_weights]}")
            self.logger.info("")  # 空行分隔

        # x_flat: [B*N, C]
        x_flat = x.reshape(-1, C)

        outputs = 0
        for i in range(self.top_k):
            expert_idx = topk_idx[..., i].reshape(-1)   # [B*N]
            mask = F.one_hot(expert_idx, num_classes=self.num_experts).float()  # [B*N, num_experts]

            # apply each expert
            expert_outs = []
            for e_id, expert in enumerate(self.experts):
                selected = mask[:, e_id].unsqueeze(-1) * x_flat
                expert_outs.append(expert(selected))
            expert_outs = torch.stack(expert_outs, dim=1)  # [B*N, num_experts, C]

            outputs = outputs + torch.sum(expert_outs * mask.unsqueeze(-1), dim=1) * topk_val[..., i].reshape(-1, 1)

        # reshape back
        outputs = outputs.reshape(B, N, C)
        return outputs
        # aux_loss = None
        # # if return_aux_loss:
        #     # === 负载均衡 loss ===
        #     # (1) 每个 expert 实际使用的 token 比例
        
        # mask_all = F.one_hot(topk_idx[..., 0].reshape(-1), num_classes=self.num_experts).float()
        # f = mask_all.mean(dim=0)  # [num_experts]

        # # (2) router 平均分配概率
        # p = probs.mean(dim=(0, 1))  # [num_experts]

        # # (3) Switch Transformer 风格 loss: (1 - E * sum(f * p))^2
        # aux_loss = (1.0 - self.num_experts * (f * p).sum()).pow(2)

        # return (outputs, aux_loss) if return_aux_loss else outputs

        # return outputs

    def load_from_mlp(self, mlp: Mlp, noise_scale=0.0):
        """
        把原始 MLP 权重复制到所有专家。
        """
        state_dict = mlp.state_dict()
        for expert in self.experts:
            expert.load_state_dict(state_dict)
            if noise_scale > 0:
                for p in expert.parameters():
                    p.data.add_(torch.randn_like(p) * noise_scale)
