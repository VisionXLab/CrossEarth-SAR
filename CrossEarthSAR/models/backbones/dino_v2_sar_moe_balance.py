# -----------------------------------------------------------------------------
# DINOv2 Backbone with MoE FFN —— 精简版 + 形状注释(使用你的真实示例数值)
# 示例固定：输入图像 [B,3,H,W] = [4,3,512,512]；embed后 token = 1024 + 1(cls)=1025；
# 通道 C=1024；MoE: E=6, K=1。
# 仅在初始化时打印：
#   - 单个 MoE block 的参数量 & 估算全网 MoE 参数量
#   - 全模型参数总量/可训练量
# -----------------------------------------------------------------------------

from functools import partial
import math
from typing import Sequence, Tuple, Union, Callable, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.models.builder import BACKBONES
from mmengine.model import BaseModule
from mmengine.runner.checkpoint import _load_checkpoint

from .dino_layers import (
    Mlp,
    PatchEmbed,
    SwiGLUFFNFused,
    MemEffAttention,
    NestedTensorBlock as Block,   # 注意：DINOv2的 Block
    SAR_MoEFFN_balance,               # 使用上面文件中的 MoE
)
import sys

class BlockChunk(nn.ModuleList):
    def forward(self, x):
        for b in self:
            x = b(x)
        return x


@BACKBONES.register_module()
class DinoMoEVisionTransformer_balance_sar(BaseModule):
    def __init__(
        self,
        img_size=512,               # 你的示例
        patch_size=16,
        in_chans=3,
        embed_dim=1024,             # 你的示例 C=1024
        depth=24,                   # 你的模型深度（示例打印里有到 L23）
        num_heads=16,               # 与 embed_dim 匹配
        mlp_ratio=4.0,
        qkv_bias=True,
        ffn_bias=True,
        proj_bias=True,
        drop_path_rate=0.0,
        drop_path_uniform=False,
        init_values=None,
        embed_layer=PatchEmbed,
        act_layer=nn.GELU,
        block_fn=partial(Block, attn_class=MemEffAttention),
        ffn_layer="moe",            # 这里直接设为 "moe"
        block_chunks=1,
        out_indices=[7, 11, 15, 23],# 你的示例会在这些层导出特征
        init_cfg=None,
        # MoE 配置（与示例一致）
        moe_num_experts=5,          # E=6或者5
        moe_top_k=1,                # K=1
        moe_aux_loss_weight=0.01,
    ):
        super().__init__(init_cfg)
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.out_indices = out_indices

        self.num_features = self.embed_dim = embed_dim   # C=1024
        self.num_tokens = 1
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        # Patch Embed:
        # 输入:  图像 x [B,3,512,512] = [4,3,512,512]
        # 输出:  patch tokens [B, 1024, 1024] (512/16=32, 32*32=1024)
        self.patch_embed = embed_layer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches  # = 32*32 = 1024 (示例)
        # 加上一个 cls token -> 总 token 数 = 1025
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))      # [1,1,1024]
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        # 形状: [1, 1025, 1024]

        # stochastic depth
        if drop_path_uniform:
            dpr = [drop_path_rate] * depth
        else:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        # 选择 FFN 类型（MoE 时使用 partial 注入参数）
        if ffn_layer == "mlp":
            ffn_layer = Mlp
        elif ffn_layer in ("swiglufused", "swiglu"):
            ffn_layer = SwiGLUFFNFused
        elif ffn_layer == "identity":
            def f(*args, **kwargs):
                return nn.Identity()
            ffn_layer = f
        elif ffn_layer == "moe":
            ffn_layer = partial(
                SAR_MoEFFN_balance,
                num_experts=moe_num_experts,     # 6 或者 5
                top_k=moe_top_k,                 # 1
                aux_loss_weight=moe_aux_loss_weight,
            )
        else:
            raise NotImplementedError

        # 构建 Blocks（24 层示例）
        blocks_list = [
            block_fn(
                dim=embed_dim,                    # 1024
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                ffn_layer=ffn_layer,              # MoE 会在这里构造
                init_values=init_values,
            )
            for i in range(depth)
        ]

        # chunk 包装（可选）
        if block_chunks > 0:
            self.chunked_blocks = True
            chunked_blocks: List[List[nn.Module]] = []
            chunksize = depth // block_chunks
            for i in range(0, depth, chunksize):
                chunked_blocks.append([nn.Identity()] * i + blocks_list[i : i + chunksize])
            self.blocks = nn.ModuleList([BlockChunk(p) for p in chunked_blocks])
        else:
            self.chunked_blocks = False
            self.blocks = nn.ModuleList(blocks_list)

        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self._set_moe_layer_ids()
        self._moe_print_flag = 0
    # ------------------------- 权重初始化 / 迁移 -------------------------
    def init_weights(self):
        """
        先让 mmseg 按 init_cfg 常规初始化；
        若 init_cfg 指定 checkpoint，则将旧的 blocks.i.mlp.fc1/fc2 复制到每层 MoE 的所有专家。
        """
        super().init_weights()
        # hits = 0
        # for blk in self.blocks:  # 你现在的写法
        #     if hasattr(blk, "mlp") and isinstance(blk.mlp, SAR_MoEFFN_balance):
        #         hits += 1
        # print("[debug] hits =", hits)

        if self.init_cfg is not None and "checkpoint" in self.init_cfg:
            ckpt_path = self.init_cfg["checkpoint"]
            ckpt = _load_checkpoint(ckpt_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt)

            # 把旧的 blocks.i.mlp.fc1/fc2 -> 复制到所有专家
            for i, blk in enumerate(self.blocks):
                if hasattr(blk, "mlp") and isinstance(blk.mlp, SAR_MoEFFN_balance):
                    prefix = f"blocks.{i}.mlp"
                    if f"{prefix}.fc1.weight" not in state:
                        continue
                    fc1_w = state[f"{prefix}.fc1.weight"].clone()
                    fc1_b = state[f"{prefix}.fc1.bias"].clone()
                    fc2_w = state[f"{prefix}.fc2.weight"].clone()
                    fc2_b = state[f"{prefix}.fc2.bias"].clone()
                    for expert in blk.mlp.experts:
                        expert.fc1.weight.data.copy_(fc1_w)
                        expert.fc1.bias.data.copy_(fc1_b)
                        expert.fc2.weight.data.copy_(fc2_w)
                        expert.fc2.bias.data.copy_(fc2_b)


        self._print_moe_params()
        self._count_parameters()
        import time
        time.sleep(10)

    def _print_moe_params(self):
        """打印：单个 MoE block 的参数量；以及按层数估算的总 MoE 参数量。"""
        n_blocks = 0
        one_block_params = None  
        for blk in self.blocks:
            if hasattr(blk, "mlp") and isinstance(blk.mlp, SAR_MoEFFN_balance):
                n_blocks += 1
                if one_block_params is None:
                    one_block_params = sum(p.numel() for p in blk.mlp.parameters())
        if one_block_params is not None:
            print(f"[Param Debug] one MoE block params = {one_block_params}")
            print(f"[Param Debug] estimated all MoE blocks ×{n_blocks} = {one_block_params * n_blocks}")

    def _count_parameters(self):
        """打印：整个模型参数总量与可训练参数量（单位：M）。"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Param Summary] Total params = {total/1e6:.2f} M")
        print(f"[Param Summary] Trainable params = {trainable/1e6:.2f} M")

    # ----------------------------- 前向逻辑 -----------------------------
    def interpolate_pos_encoding(self, x, w, h):
        """
        输入示例：
          x:   [4, 1+1024, 1024] = [4, 1025, 1024]
          w=h=512, patch_size=16 -> 网格 32x32，总 token=1024 + cls
        返回：
          pos_embed: [1, 1025, 1024] 广播到 batch
        """
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1                   # 1024
        N = self.pos_embed.shape[1] - 1           # 1024
        if npatch == N and w == h:
            return self.pos_embed
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]                         # 1024
        w0 = w // self.patch_size                 # 32
        h0 = h // self.patch_size                 # 32
        w0, h0 = w0 + 0.1, h0 + 0.1

        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode="bicubic",
        )
        assert (int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1])
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    def prepare_tokens_with_masks(self, x, masks=None):
        """
        输入图像:      x [4, 3, 512, 512]
        PatchEmbed后:  tokens [4, 1024, 1024]
        加 cls/pos 后: x [4, 1025, 1024]
        """
        B, nc, w, h = x.shape
        x = self.patch_embed(x)   # [4, 1024, 1024]
        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)

        x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)  # [4, 1025, 1024]
        x = x + self.interpolate_pos_encoding(x, w, h)               # [4, 1025, 1024]
        return x

    def forward_features_list(self, x_list, masks_list):
        """
        Nested 输入（多尺度/多张），与 MemEffAttention 搭配使用时走该分支。
        每个项形状同上：单项 prepare 后为 [4, 1025, 1024]，再进入每层 Block。
        """
        x = [self.prepare_tokens_with_masks(x, masks) for x, masks in zip(x_list, masks_list)]
        for blk in self.blocks:
            x = blk(x)

        output = []
        for x_, masks in zip(x, masks_list):
            x_norm = self.norm(x_)                         # [4, 1025, 1024]
            output.append(
                {
                    "x_norm_clstoken": x_norm[:, 0],      # [4, 1024]
                    "x_norm_patchtokens": x_norm[:, 1:],  # [4, 1024, 1024]
                    "x_prenorm": x_,                      # [4, 1025, 1024]
                    "masks": masks,
                }
            )
        return output

    def compute_sar_descriptor(self, x):
        """
        计算用于跨域引导的 SAR 统计特征（基于原图像层）。
        输入:
            x: [B, C, H, W]  SAR 图像（幅度或强度，可为单通道或多通道）
        输出:
            sar_feats: [B, 3]  图像级统计特征向量
                [ OrientationEntropy, ENL, LocalRoughness ]
        
        对应跨域动机：
        - 几何差异 (A)：Orientation Entropy 反映入射角变化与阴影方向分布；
        - 系统差异 (B)：ENL 表征 speckle 噪声强度与平台特性；
        - 场景差异 (C)：Local Roughness 衡量散射体粗糙度与地物纹理复杂度。
        所有指标均在 log 强度域上计算，对幅度归一化不敏感。
        """
        imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        imagenet_std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)


        x = x * imagenet_std + imagenet_mean
        x = torch.clamp(x, 0.0, 1.0)
        # import os
        # import torchvision.utils as vutils

        # save_dir = "/mnt/innovator/data/science/crossearthsar/debug_sar_denorm"
        # os.makedirs(save_dir, exist_ok=True)

        # # 只保存前 4 张
        # for i in range(min(4, x.shape[0])):
        #     vutils.save_image(x[i], os.path.join(save_dir, f"denorm_{i}.png"))

        # sys.exit()
        B = x.size(0)
        x = x.mean(dim=1, keepdim=True).abs()        # [B,1,H,W] → 强度
        log_i = torch.log1p(x).float()               # 对数域稳定性更好

        # ===============================================================
        # (1) Orientation Entropy —— 成像几何差异
        # ---------------------------------------------------------------
        # 原理：入射角/阴影方向改变 → 图像方向分布变化
        # 实现：统计梯度方向的分布熵 H = -Σ p(θ) log p(θ)
        # ===============================================================
        sobel_x = torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]],
                       device=x.device, dtype=x.dtype).unsqueeze(0)  # [1,1,3,3]
        sobel_y = torch.tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]],
                            device=x.device, dtype=x.dtype).unsqueeze(0)

        gx = F.conv2d(log_i, sobel_x, padding=1)
        gy = F.conv2d(log_i, sobel_y, padding=1)
        grad_angle = torch.atan2(gy, gx)
        # 统计角度直方图（8个方向足够表达几何结构）
        hist = torch.histc(grad_angle.flatten(), bins=8, min=-3.14, max=3.14)
        p = hist / (hist.sum() + 1e-6)
        orient_entropy = (-(p * torch.log(p + 1e-6)).sum()).expand(B, 1)

        # ===============================================================
        # (2) ENL —— 系统噪声差异
        # ---------------------------------------------------------------
        # 原理：不同雷达平台 → 不同 speckle 结构 / 多视数 L
        # 定义：ENL = (μ / σ)^2
        # 大 ENL → 平滑区域（高多视数、低噪声）
        # 小 ENL → speckle 较强（系统噪声显著）
        # ===============================================================
        mean = log_i.mean(dim=[2, 3])
        std = log_i.std(dim=[2, 3])
        enl = (mean / (std + 1e-6)) ** 2  # [B,1]

        # ===============================================================
        # (3) Local Roughness —— 场景散射差异
        # ---------------------------------------------------------------
        # 原理：地表粗糙度/植被结构 → 散射体密度不同
        # 实现：局部方差的均值，反映纹理复杂度
        # ===============================================================
        pool = F.avg_pool2d(log_i, kernel_size=7, stride=7)
        roughness = pool.var(dim=[2, 3])  # [B,1]

        # 拼接为最终向量 [B,3]
        sar_feats = torch.cat([orient_entropy, enl, roughness], dim=1)
        return sar_feats


    # ---------------- 前向 ----------------
    def forward_features(self, x, masks=None):
        B, _, h, w = x.shape
        sar_feats = self.compute_sar_descriptor(x)  # [B, D_s]
        # print(sar_feats)
        # sys.exit()
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)
        x = x + self.pos_embed

        outs = []
        for idx, blk in enumerate(self.blocks):
            if hasattr(blk, 'mlp') and isinstance(blk.mlp, SAR_MoEFFN_balance):
                blk.mlp.sar_feat = sar_feats  # 注入到MoE层
            x = blk(x)
            if idx in self.out_indices:
                t = x[:, 1:, :].permute(0, 2, 1).reshape(B, -1, h // self.patch_size, w // self.patch_size)
                outs.append(t)

        # ===== 每 200 iter 打印 MoE 分布 =====
        if self.training and hasattr(self, '_moe_print_flag'):
            self._moe_print_flag += 1
            if self._moe_print_flag % 200 == 0:          # 200 的倍数
                self._dump_moe_stats(self._moe_print_flag)
        # =====================================
        return outs

    def forward(self, *args, **kwargs):
        ret = self.forward_features(*args, **kwargs)
        # print(ret)
        save_umap = True
        if isinstance(ret[0], torch.Tensor):
            ret[0] = F.interpolate(
                ret[0], scale_factor=4, mode="bilinear", align_corners=False 
            )
            ret[1] = F.interpolate(
                ret[0], scale_factor=2, mode="bilinear", align_corners=False  
            )
            ret[3] = F.interpolate(
                ret[0], scale_factor=0.5, mode="bilinear", align_corners=False 
            )
        else:
            ret[0][0] = F.interpolate(
                ret[0][0], scale_factor=4, mode="bilinear", align_corners=False
            )
            ret[0][1] = F.interpolate(
                ret[0][1], scale_factor=2, mode="bilinear", align_corners=False
            )
            ret[0][3] = F.interpolate(
                ret[0][3], scale_factor=0.5, mode="bilinear", align_corners=False
            )
 
        return ret

    def _iter_all_blocks(self):
        if getattr(self, 'chunked_blocks', False):
            # chunked 模式：self.blocks 是 ModuleList[BlockChunk, ...]
            for chunk in self.blocks:
                for b in chunk:
                    if not isinstance(b, nn.Identity):
                        yield b
        else:
            # 普通模式：self.blocks 就是 ModuleList[Block, ...]
            for b in self.blocks:
                yield b

    def _set_moe_layer_ids(self):
        """给每个 MoE 层写 layer_id，方便调试/打印。"""
        lid = 0
        for blk in self._iter_all_blocks():
            if hasattr(blk, 'mlp') and isinstance(blk.mlp, SAR_MoEFFN_balance):
                blk.mlp.layer_id = lid
                lid += 1

    def gather_moe_aux_loss(self):
        """返回所有 MoE 层 aux-loss 的平均；若没有 MoE 则返回 0。"""
        aux = []
        for blk in self._iter_all_blocks():
            if hasattr(blk, 'mlp') and isinstance(blk.mlp, SAR_MoEFFN_balance):
                aux.append(blk.mlp.last_aux_loss)
        if not aux:
            return self.pos_embed.new_tensor(0.)
        return torch.stack(aux).mean()


    def _dump_moe_stats(self, flag: int):
        from mmengine.logging import MMLogger

        logger = MMLogger.get_current_instance()

        E = None
        hard_all = []
        soft_all = []
        for blk in self._iter_all_blocks():
            if hasattr(blk, 'mlp') and hasattr(blk.mlp, '_moe_buf'):
                buf = blk.mlp._moe_buf
                if buf.get('hard', None) is not None:
                    v_h = buf['hard'].detach().to(torch.float32)
                    v_s = buf.get('soft', torch.zeros_like(v_h)).detach().to(torch.float32)
                    if E is None:
                        E = v_h.numel()
                    hard_all.append(v_h)
                    soft_all.append(v_s)

        if E is None or len(hard_all) == 0:
            return

        hard_stack = torch.stack(hard_all, dim=0)  # [L, E]
        soft_stack = torch.stack(soft_all, dim=0)  # [L, E]
        L = hard_stack.size(0)

        # 逐层归一化
        total_hard_per_layer = hard_stack.sum(dim=1, keepdim=True).clamp_min(1.0)
        total_soft_per_layer = soft_stack.sum(dim=1, keepdim=True).clamp_min(1.0)
        hard_pct = hard_stack / total_hard_per_layer
        soft_pct = soft_stack / total_soft_per_layer

        # 摘要标量：每层在专家维的 max/min/std，然后再对层求平均
        h_max = hard_pct.max(dim=1).values.mean().item()
        h_min = hard_pct.min(dim=1).values.mean().item()
        h_std = hard_pct.std(dim=1).mean().item()

        # 注意这里用 flag 原值（你那边是迭代计数器）
        logger.info('[MoE] iter=%d max-min=%.3f-%.3f std=%.3f', int(flag), h_max, h_min, h_std)

        # 每层一条曲线：std 作为负载不均衡度
        dist_dict = {f'moe_hard_L{i}': hard_pct[i].std().item() for i in range(L)}
        dist_dict.update({f'moe_soft_L{i}': soft_pct[i].std().item() for i in range(L)})
        logger.info('MoE dist', extra=dist_dict)

        # 清空缓冲，避免累积
        for blk in self._iter_all_blocks():
            if hasattr(blk, 'mlp') and hasattr(blk.mlp, '_moe_buf'):
                blk.mlp._moe_buf['hard'] = None
                blk.mlp._moe_buf['soft'] = None






