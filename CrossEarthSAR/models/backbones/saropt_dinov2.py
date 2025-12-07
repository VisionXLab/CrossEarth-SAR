from functools import partial
import math
import os
from typing import Sequence, Tuple, Union, Callable

import torch
import torch.nn as nn
import torch.utils.checkpoint
from mmseg.models.builder import BACKBONES, MODELS
from mmengine.model import BaseModule
import torch.nn.functional as F
from .dino_layers import (
    Mlp,
    PatchEmbed,
    SwiGLUFFNFused,
    MemEffAttention,
    NestedTensorBlock as Block,
)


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


@BACKBONES.register_module()
class SarOptDinoVisionTransformer(BaseModule):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=24,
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
        out_indices=[7, 11, 15, 23],        # block_chunks=0,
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
            init_values (float): layer-scale init values
            embed_layer (nn.Module): patch embedding layer
            act_layer (nn.Module): MLP activation layer
            block_fn (nn.Module): transformer block class
            ffn_layer (str): "mlp", "swiglu", "swiglufused" or "identity"
            block_chunks: (int) 强制设置为0，不使用chunks分组
        """
        super().__init__(init_cfg)
        # 强制设置block_chunks为0，不使用chunks
        # block_chunks = 0
        
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.out_indices = out_indices

        # self.depth = depth

        self.num_features = (
            self.embed_dim
        ) = embed_dim  # num_features for consistency with other models
        self.num_tokens = 1
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        # 共享部分的patch embedding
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
            dpr = [
                x.item() for x in torch.linspace(0, drop_path_rate, depth)
            ]  # stochastic depth decay rule

        if ffn_layer == "mlp":
            ffn_layer = Mlp
        elif ffn_layer == "swiglufused" or ffn_layer == "swiglu":
            ffn_layer = SwiGLUFFNFused
        elif ffn_layer == "identity":
            
            def f(*args, **kwargs):
                return nn.Identity()
            
            ffn_layer = f
        else:
            raise NotImplementedError

        # 创建三个backbone，分别是：共享的、SAR专用的和光学专用的
        # 1. 共享backbone
        shared_blocks_list = nn.ModuleList([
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
        ])
        
        # 2. SAR专用backbone
        sar_blocks_list = nn.ModuleList([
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
        ])
        
        # 3. 光学专用backbone
        opt_blocks_list = nn.ModuleList([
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
        ])
        
        # 直接使用ModuleList，不使用BlockChunk
        self.chunked_blocks = False
        
        self.blocks = shared_blocks_list
        self.sar_blocks = sar_blocks_list
        self.opt_blocks = opt_blocks_list

        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()
        
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        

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
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8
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

    def is_optical_image(self, img_name):
        """
        判断输入图像是光学图像还是SAR图像
        光学图像文件名中包含"_opt" SAR图像不包含
        """
        if img_name is None:
            return False  # 默认作为SAR图像处理
        return "_opt" in img_name


    def forward_features(self, x, img_name=None, masks=None):
        """
        前向特征提取，支持根据图像类型选择不同的backbone
        
        Args:
            x: 输入图像张量
            img_name: 图像名称，用于判断图像类型
            masks: 可选掩码
        """
        B, _, h, w = x.shape
        H, W = h // self.patch_size, w // self.patch_size
        
        # 准备tokens
        x_image = x
        x = self.prepare_tokens_with_masks(x, masks)
        
        # 通过共享backbone提取特征
        shared_features = []
        x_shared = x.clone()
        for idx, blk in enumerate(self.blocks):
            x_shared = blk(x_shared)
            if idx in self.out_indices:
                shared_features.append(
                    x_shared[:, 1:, :].permute(0, 2, 1).reshape(B, -1, H, W).contiguous()
                )
        
        # 判断是光学还是SAR图像
        is_optical = self.is_optical_image(img_name)
        
        # 使用专用backbone提取特征
        if is_optical:
            # 光学图像使用专用backbone
            specific_features = []
            x_specific = x.clone()
            for idx, blk in enumerate(self.opt_blocks):
                x_specific = blk(x_specific)
                if idx in self.out_indices:
                    specific_features.append(
                        x_specific[:, 1:, :].permute(0, 2, 1).reshape(B, -1, H, W).contiguous()
                    )
        else:
            # SAR图像使用专用backbone
            specific_features = []
            x_specific = x.clone()
            for idx, blk in enumerate(self.sar_blocks):
                x_specific = blk(x_specific)
                if idx in self.out_indices:
                    specific_features.append(
                        x_specific[:, 1:, :].permute(0, 2, 1).reshape(B, -1, H, W).contiguous()
                    )
        
        return shared_features, specific_features, is_optical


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


    def forward(self, x, img_name=None, masks=None):
        """
        模型前向传播
        
        Args:
            x: 输入图像张量
            img_name: 图像名称，用于判断图像类型
            masks: 可选掩码
        """
        # 提取特征
        shared_features, specific_features, is_optical = self.forward_features(x, img_name, masks)
        
        # 简单的特征融合：相加取平均
        ret_combine = []
        for shared_feat, specific_feat in zip(shared_features, specific_features):
            # 简单的特征融合
            fused_feat = (shared_feat + specific_feat) / 2.0
            ret_combine.append(fused_feat)
        
        # 对不同层级的特征进行尺度调整
        if isinstance(ret_combine[0], torch.Tensor):
            ret_combine[0] = F.interpolate(
                ret_combine[0], scale_factor=4, mode="bilinear", align_corners=False 
            )
            ret_combine[1] = F.interpolate(
                ret_combine[1], scale_factor=2, mode="bilinear", align_corners=False  
            )
            ret_combine[3] = F.interpolate(
                ret_combine[3], scale_factor=0.5, mode="bilinear", align_corners=False 
            )
        else:
            ret_combine[0][0] = F.interpolate(
                ret_combine[0][0], scale_factor=4, mode="bilinear", align_corners=False
            )
            ret_combine[0][1] = F.interpolate(
                ret_combine[0][1], scale_factor=2, mode="bilinear", align_corners=False
            )
            ret_combine[0][3] = F.interpolate(
                ret_combine[0][3], scale_factor=0.5, mode="bilinear", align_corners=False
            )
        
        # 保持与原来接口一致，返回特征列表，而不是元组
        return ret_combine
