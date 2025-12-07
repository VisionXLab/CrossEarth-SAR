# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from functools import partial
import math
from typing import Sequence, Tuple, Union, Callable
import sys
import torch
import torch.nn as nn
import torch.utils.checkpoint
from mmseg.models.builder import BACKBONES
from mmengine.model import BaseModule
import torch.nn.functional as F
from .dino_layers import (
    Mlp,
    PatchEmbed,
    SwiGLUFFNFused,
    MemEffAttention,
    NestedTensorBlock as Block,
    MoEFFN,   # >>> 修改：引入 MoEFFN
)
import os
from mmengine.runner.checkpoint import _load_checkpoint


def named_apply(
    fn: Callable, module: nn.Module, name="", depth_first=True, include_root=False
) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name
        named_apply(
            fn=fn,
            module=child_module,
            name=child_name,
            depth_first=depth_first,
            include_root=True,
        )
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


class BlockChunk(nn.ModuleList):
    def forward(self, x):
        for b in self:
            x = b(x)
        return x


@BACKBONES.register_module()
class DinoMoEVisionTransformer(BaseModule):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        ffn_bias=True,
        proj_bias=True,
        drop_path_rate=0.0,
        drop_path_uniform=False,
        init_values=None,  # for layerscale: None or 0 => no layerscale
        embed_layer=PatchEmbed,
        act_layer=nn.GELU,
        block_fn=partial(Block, attn_class=MemEffAttention),
        ffn_layer="mlp",
        block_chunks=1,
        out_indices=[7, 11, 15, 23],
        init_cfg=None,
    ):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            proj_bias (bool): enable bias for proj in attn if True
            ffn_bias (bool): enable bias for ffn if True
            drop_path_rate (float): stochastic depth rate
            drop_path_uniform (bool): apply uniform drop rate across blocks
            weight_init (str): weight init scheme
            init_values (float): layer-scale init values
            embed_layer (nn.Module): patch embedding layer
            act_layer (nn.Module): MLP activation layer
            block_fn (nn.Module): transformer block class
            ffn_layer (str): "mlp", "swiglu", "swiglufused" or "identity" or "moe"
            block_chunks: (int) split block sequence into block_chunks units for FSDP wrap
        """
        super().__init__(init_cfg)
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.out_indices = out_indices

        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 1
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        self.patch_embed = embed_layer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches
        self.umap_count = 0
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + self.num_tokens, embed_dim)
        )

        if drop_path_uniform is True:
            dpr = [drop_path_rate] * depth
        else:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        # 支持 “moe” 选项
        if ffn_layer == "mlp":
            ffn_layer = Mlp
        elif ffn_layer == "swiglufused" or ffn_layer == "swiglu":
            ffn_layer = SwiGLUFFNFused
        elif ffn_layer == "identity":
            def f(*args, **kwargs):
                return nn.Identity()
            ffn_layer = f
        elif ffn_layer == "moe":
            ffn_layer = partial(MoEFFN, num_experts=6, top_k=1, debug_expert_selection=True)
        else:
            raise NotImplementedError

        blocks_list = [
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                ffn_layer=ffn_layer,
                init_values=init_values,
            )
            for i in range(depth)
        ]
        if block_chunks > 0:
            self.chunked_blocks = True
            chunked_blocks = []
            chunksize = depth // block_chunks
            for i in range(0, depth, chunksize):
                chunked_blocks.append(
                    [nn.Identity()] * i + blocks_list[i : i + chunksize]
                )
            self.blocks = nn.ModuleList([BlockChunk(p) for p in chunked_blocks])
        else:
            self.chunked_blocks = False
            self.blocks = nn.ModuleList(blocks_list)

        # 为MoE FFN设置层ID
        self._set_moe_layer_ids()

        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()

        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

        # >>> 修改：尝试加载原 MLP 权重到 MoE（如果选用了 “moe”）
        # self._init_moe_from_mlp()

        # >>> 修改：打印 MoE 参数（第一层 MoE + 全层估算）
        self._print_moe_params()


    def init_weights(self):
        """初始化权重，并将 checkpoint 的 MLP 参数拷贝到 MoE。"""
        # 先走父类逻辑（mmseg 会处理 init_cfg 加载）
        super().init_weights()

        # 如果 init_cfg 提供了 checkpoint，则手动拷贝 MLP → MoE
        if self.init_cfg is not None and "checkpoint" in self.init_cfg:
            ckpt_path = self.init_cfg["checkpoint"]
            ckpt = _load_checkpoint(ckpt_path, map_location="cpu")
            state_dict = ckpt.get("state_dict", ckpt)

            print(f"[Init] raw checkpoint loaded from {ckpt_path}")

            for i, blk in enumerate(self.blocks):
                if hasattr(blk, "mlp") and isinstance(blk.mlp, MoEFFN):
                    prefix = f"blocks.{i}.mlp"
                    if prefix + ".fc1.weight" not in state_dict:
                        continue

                    # 拷贝原始 MLP 参数
                    fc1_w = state_dict[prefix + ".fc1.weight"].clone()
                    fc1_b = state_dict[prefix + ".fc1.bias"].clone()
                    fc2_w = state_dict[prefix + ".fc2.weight"].clone()
                    fc2_b = state_dict[prefix + ".fc2.bias"].clone()

                    for e, expert in enumerate(blk.mlp.experts):
                        expert.fc1.weight.data.copy_(fc1_w)
                        expert.fc1.bias.data.copy_(fc1_b)
                        expert.fc2.weight.data.copy_(fc2_w)
                        expert.fc2.bias.data.copy_(fc2_b)

                    # print(f"[Init] Copied MLP → MoE experts for block {i}")

                    # # Debug check（确认 MoE 参数和原始一致）
                    # print(f"[Debug] block {i} fc1_w[:2, :5] =\n{fc1_w[:2, :5]}")
                    # print(f"[Debug] expert[0].fc1.weight[:2, :5] =\n{blk.mlp.experts[0].fc1.weight[:2, :5]}")
                    # print(f"[Debug] expert[1].fc1.weight[:2, :5] =\n{blk.mlp.experts[1].fc1.weight[:2, :5]}")
                    # break  # 打印一次就够

        # 打印 MoE 参数量
        self._print_moe_params()

        # 打印全模型参数量
        self._count_parameters()

    def _set_moe_layer_ids(self):
        """为MoE FFN设置层ID，用于调试打印"""
        if self.chunked_blocks:
            # 处理chunked blocks的情况
            layer_id = 0
            for chunk in self.blocks:
                for block in chunk:
                    if hasattr(block, 'mlp') and isinstance(block.mlp, MoEFFN):
                        block.mlp.layer_id = layer_id
                        layer_id += 1
        else:
            # 处理普通blocks的情况
            for layer_id, block in enumerate(self.blocks):
                if hasattr(block, 'mlp') and isinstance(block.mlp, MoEFFN):
                    block.mlp.layer_id = layer_id

    def set_moe_debug(self, debug=True):
        """设置MoE调试打印开关"""
        if self.chunked_blocks:
            for chunk in self.blocks:
                for block in chunk:
                    if hasattr(block, 'mlp') and isinstance(block.mlp, MoEFFN):
                        block.mlp.debug_expert_selection = debug
        else:
            for block in self.blocks:
                if hasattr(block, 'mlp') and isinstance(block.mlp, MoEFFN):
                    block.mlp.debug_expert_selection = debug

    def _print_moe_params(self):
        """打印 MoE 模块的参数量。"""
        for blk in self.blocks:
            if hasattr(blk, "mlp") and isinstance(blk.mlp, MoEFFN):
                total = sum(p.numel() for p in blk.mlp.parameters())
                print(f"[Param Debug] one MoE block params = {total}")
                print(f"[Param Debug] estimated all MoE blocks ×{len(self.blocks)} = {total * len(self.blocks)}")
                break

    def _count_parameters(self):
        """打印整个模型的参数量。"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Param Summary] Total params = {total/1e6:.2f} M")
        print(f"[Param Summary] Trainable params = {trainable/1e6:.2f} M")


    def interpolate_pos_encoding(self, x, w, h):
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        w0, h0 = w0 + 0.1, h0 + 0.1

        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(
                1, int(math.sqrt(N)), int(math.sqrt(N)), dim
            ).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode="bicubic",
        )

        assert (
            int(w0) == patch_pos_embed.shape[-2]
            and int(h0) == patch_pos_embed.shape[-1]
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(
            previous_dtype
        )

    def prepare_tokens_with_masks(self, x, masks=None):
        B, nc, w, h = x.shape
        x = self.patch_embed(x)
        if masks is not None:
            x = torch.where(
                masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x
            )

        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + self.interpolate_pos_encoding(x, w, h)

        return x

    def forward_features_list(self, x_list, masks_list):
        x = [
            self.prepare_tokens_with_masks(x, masks)
            for x, masks in zip(x_list, masks_list)
        ]
        for blk in self.blocks:
            x = blk(x)

        all_x = x
        output = []
        for x, masks in zip(all_x, masks_list):
            x_norm = self.norm(x)
            output.append(
                {
                    "x_norm_clstoken": x_norm[:, 0],
                    "x_norm_patchtokens": x_norm[:, 1:],
                    "x_prenorm": x,
                    "masks": masks,
                }
            )
        return output

    def forward_features(self, x, masks=None):
        B, _, h, w = x.shape
        if isinstance(x, list):
            return self.forward_features_list(x, masks)

        x = self.prepare_tokens_with_masks(x, masks)
        outs = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if idx in self.out_indices:
                outs.append(
                    x[:, 1:, :]
                    .permute(0, 2, 1)
                    .reshape(B, -1, h // self.patch_size, w // self.patch_size)
                    .contiguous()
                )
        return outs

    def _get_intermediate_layers_not_chunked(self, x, n=1):
        x = self.prepare_tokens_with_masks(x)
        output, total_block_len = [], len(self.blocks)
        blocks_to_take = (
            range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        )
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in blocks_to_take:
                output.append(x)
        assert len(output) == len(
            blocks_to_take
        ), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def _get_intermediate_layers_chunked(self, x, n=1):
        x = self.prepare_tokens_with_masks(x)
        output, i, total_block_len = [], 0, len(self.blocks[-1])
        blocks_to_take = (
            range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        )
        for block_chunk in self.blocks:
            for blk in block_chunk[i:]:  # Passing the nn.Identity()
                x = blk(x)
                if i in blocks_to_take:
                    output.append(x)
                i += 1
        assert len(output) == len(
            blocks_to_take
        ), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence] = 1,  
        reshape: bool = False,
        return_class_token: bool = False,
        norm=True,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]]]:
        if self.chunked_blocks:
            outputs = self._get_intermediate_layers_chunked(x, n)
        else:
            outputs = self._get_intermediate_layers_not_chunked(x, n)
        if norm:
            outputs = [self.norm(out) for out in outputs]
        class_tokens = [out[:, 0] for out in outputs]
        outputs = [out[:, 1:] for out in outputs]
        if reshape:
            B, _, w, h = x.shape
            outputs = [
                out.reshape(B, w // self.patch_size, h // self.patch_size, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
                for out in outputs
            ]
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)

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