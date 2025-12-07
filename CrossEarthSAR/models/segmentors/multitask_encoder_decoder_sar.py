from math import sqrt
from typing import Optional
from torch import Tensor

from mmseg.models.segmentors import EncoderDecoder
from .encoder_decoder_mask import EncoderDecoder_mask
from mmseg.registry import MODELS
from mmseg.utils import ConfigType, OptConfigType, OptMultiConfig, SampleList
import torch.nn as nn
import torch.nn.functional as F
import torch
import sys
import torchvision
import pdb
import numpy as np
from mmseg.models.utils import resize
import torchvision.transforms as T
# from .styleaug import StyleAugmentor
# from torchvision.utils import save_image
toTensor = T.ToTensor()
toPIL = T.ToPILImage()

class BlockMaskGenerator:

    def __init__(self, mask_ratio, mask_block_size):
        self.mask_ratio = mask_ratio
        self.mask_block_size = mask_block_size

    @torch.no_grad()
    def generate_mask(self, imgs):
        B, _, H, W = imgs.shape

        mshape = B, 1, round(H / self.mask_block_size), round(
            W / self.mask_block_size)
        input_mask = torch.rand(mshape, device=imgs.device)
        input_mask = (input_mask > self.mask_ratio).float()   # if patch is larger than mask_ratio, the patch will be 1,
                                                                #thus the visible ratio is 1-mask_ratio
        input_mask = resize(input_mask, size=(H, W))
        return input_mask

    @torch.no_grad()
    def mask_image(self, imgs):
        input_mask = self.generate_mask(imgs)
        # use mask_token to replace the masked region
        return input_mask*imgs

class ASPPHEAD(nn.Module):
    def __init__(self, in_channels, out_channels, dilations=[1, 6, 12, 18]):
        super(ASPPHEAD, self).__init__()
        self.dilations = dilations
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dilations = dilations
        self.Convs = nn.ModuleList()
        for dilation in self.dilations:
            self.Convs.append(
                    nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, padding=dilation, dilation=dilation),
            )
        self.conv_1x1= nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)
        self.conv_1x1_2 = nn.Conv2d(self.out_channels * 4, self.out_channels, kernel_size=1) 
        self.relu = nn.ReLU()
        # self.dropout = nn.Dropout(0.3)
    def forward(self, x):
        # print(f"ASPPHEAD input shape: {x.shape}") #torch.Size([1024, 128, 128])
        x = self.conv_1x1(x) # input: 2, 1024,..., ...  output: 2,256,..., ...
        # print(f"After conv_1x1 shape: {x.shape}") #torch.Size([256, 128, 128])
        outs = []
        for conv in self.Convs:
            outs.append(conv(x))
        out = torch.cat(outs, dim=1)
        out = self.relu(self.conv_1x1_2(out))
        # out = self.dropout(out)
        return out
        
        # ## 检查输入形状并修正
        # # print(f"ASPPHEAD original input shape: {x.shape}")
        
        # # 确保输入有批次维度
        # if len(x.shape) == 3:
        #     x = x.unsqueeze(0)  # 添加批次维度
        #     # print(f"Added batch dimension: {x.shape}")
        
        # # 确保通道维度在正确的位置（索引1）
        # if x.shape[1] != self.in_channels and x.shape[0] == self.in_channels:
        #     # 如果第一个维度是通道数，调整维度顺序
        #     x = x.unsqueeze(0).permute(1, 0, 2, 3)
        #     # print(f"Permuted dimensions: {x.shape}")
        
        # # 应用第一个1x1卷积
        # x = self.conv_1x1(x)
        # # print(f"After conv_1x1 shape: {x.shape}")
        
        # # 应用ASPP分支
        # outs = []
        # for i, conv in enumerate(self.Convs):
        #     branch_out = conv(x)
        #     # print(f"Branch {i} output shape: {branch_out.shape}")
        #     outs.append(branch_out)
        
        # # 拼接分支输出
        # out = torch.cat(outs, dim=1)
        # # print(f"After concatenation shape: {out.shape}")
        
        # # 应用最后的1x1卷积
        # out = self.relu(self.conv_1x1_2(out))
        # # print(f"Final output shape: {out.shape}")
        
        # return out
        
    
class TaskHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.aspp_head = ASPPHEAD(1024, 256) 
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        self.final_conv = nn.Conv2d(256, 3, kernel_size=1)
        self.LN = nn.LayerNorm(256)

        self.feature_refine_256 = nn.Sequential(  # 维度从256到了512
            nn.Conv2d(1024, 256, kernel_size=1),
            nn.ReLU(),)

        self.MLP = nn.Conv2d(1024, 256, kernel_size=3, padding=1)


    def forward(self, x: Tensor) -> Tensor:   # turn backbone features into decoder predictions
        prediction_outs = []
        for feature in x:    # multi-scale reconstruction
            # if use ASPP Decoder
            aspp_out = self.aspp_head(feature)
            aspp_out = F.interpolate(aspp_out, size=(512, 512), mode="bilinear", align_corners=False)
            prediction_outs.append(aspp_out)
        prediction_outs = torch.cat(prediction_outs, dim=1)
        prediction_outs = self.feature_refine_256(prediction_outs)
        prediction_outs = self.final_conv(prediction_outs)
        return prediction_outs

    def loss(self, backbone_outs: Tensor, origin_images: Tensor) -> Tensor:
        origin_images = F.interpolate(origin_images, size=(512, 512), mode="bilinear", align_corners=False)
        prediction = self.forward(backbone_outs)
        
        mim_loss = self.l1_loss(prediction, origin_images)
        return mim_loss   





@MODELS.register_module()
class MultiTaskSegmentor_SAR(EncoderDecoder_mask):
    def __init__(
        self,
        backbone: ConfigType,
        decode_head: ConfigType,
        #task_head_args,
        neck: OptConfigType = None,
        auxiliary_head: OptConfigType = None,
        train_cfg: OptConfigType = None,
        test_cfg: OptConfigType = None,
        data_preprocessor: OptConfigType = None,
        pretrained: Optional[str] = None,
        init_cfg: OptMultiConfig = None,
    ):
        super().__init__(
            backbone,
            decode_head,
            neck,
            auxiliary_head,
            train_cfg,
            test_cfg,
            data_preprocessor,
            pretrained,
            init_cfg,
        )
        self.task_head = TaskHead()
        # self.task_head_style = TaskHead()
        self.mask_generator = BlockMaskGenerator(0.7, 64)
        # self.mask_generator_style = BlockMaskGenerator(0.7, 64)
        # self.mask_token = nn.Parameter(torch.zeros(1,3,1024,1024), requires_grad=True)
        self.mask_token = nn.Parameter(torch.zeros(1,3,512,512), requires_grad=True)
        # self.mask_token = nn.Parameter(torch.zeros(1,3,384,384), requires_grad=True)


        # self.contrasitve_head = ContrastiveHead()
        self.transform = T.Compose([
            T.RandomResizedCrop(256, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            T.ToTensor()
        ])
        self.iteration = 0 
        self.feature_save = None
        self.masked_feature_save = None

    def loss(self, inputs: Tensor, data_samples: SampleList) -> dict:

        saveimage = False
        device = inputs.device

        mean = torch.tensor([123.675, 116.28, 103.53]).to(device).view(3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).to(device).view(3, 1, 1)

        input_mask  = self.mask_generator.generate_mask(inputs)
        masked_inputs = inputs * input_mask + (1 - input_mask) * self.mask_token
        
        # 不需要看，这个是保存图片的代码，debug用
        if saveimage ==True:
        # Save input as images
            for i in range(len(inputs)):
                mask_input_image = (masked_inputs[i] * std) + mean
                mask_input_image = mask_input_image.clamp(0, 255).byte()
                mask_input_image = mask_input_image.permute(1, 2, 0).cpu().numpy()
                mask_input_image = T.ToPILImage()(mask_input_image)
                mask_input_image.save(f"./images_test/mask_input_{self.iteration}.png")
                input_image = (inputs[i] * std) + mean
                input_image = (input_image*255).byte()
                input_image = input_image.permute(1, 2, 0).cpu().numpy()
                input_image = T.ToPILImage()(input_image)
                input_image.save(f"./images_test/input_{self.iteration}.png")
                mask_input_image = (input_mask[i] * 255).byte()
                mask_input_image = mask_input_image.permute(1, 2, 0).cpu().numpy()
                mask_input_image = T.ToPILImage()(mask_input_image)
                mask_input_image.save(f"./images_test/mask_{self.iteration}.png")
                mask_input_image2 = (style_mask[i] * 255).byte()
                mask_input_image2 = mask_input_image2.permute(1, 2, 0).cpu().numpy()
                mask_input_image2 = T.ToPILImage()(mask_input_image2)
                mask_input_image2.save(f"./images_test/mask_style_{self.iteration}.png")

        '''对原图进行特征提取'''
        x = self.extract_feat(inputs, is_cross=False)
        # for i in range(len(x)):
        #     print(x[i].size())
        # sys.exit()
        '''使用mask2former做分割任务'''
        losses = dict()
        loss_decode = self._decode_head_forward_train(x, data_samples)
        losses.update(loss_decode)

        if self.with_auxiliary_head:
            loss_aux = self._auxiliary_head_forward_train(x, data_samples)
            losses.update(loss_aux)

        '''对masked 图片进行特征提取'''
        masked_x = self.extract_feat(masked_inputs)
        # print(type(masked_x))
        # sys.exit()
        # masked_x_no_tokens = masked_x[0]
        '''torch.Size([1, 1024, 256, 256])
            torch.Size([1, 1024, 128, 128])
            torch.Size([1, 1024, 64, 64])
            torch.Size([1, 1024, 32, 32])'''
        # print(masked_x_no_tokens.size())
        # sys.exit()
        '''使用一个额外的任务头做MIM'''
        task_loss = self.task_head.loss(backbone_outs=masked_x, origin_images=inputs) #task_loss = self.task_head.loss(backbone_outs= masked_x_no_tokens, origin_images=inputs)
        losses["mask_loss"] = task_loss
        
        self.iteration += 1
        del x, masked_x

        '''返回损失'''
        return losses
