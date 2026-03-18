<div align="center">
  
<h1><img src="images/CrossEarth-SAR.png" width="8%"> CrossEarth-SAR: A SAR-Centric and Billion-Scale Geospatial Foundation Model for Domain Generalizable Semantic Segmentation</h1>

[Ziqi Ye](https://scholar.google.com/citations?hl=zh-CN&user=GA0gV5cAAAAJ)<sup>1, 2 ∗</sup>, [Ziyang Gong](https://scholar.google.com/citations?user=cWip8QgAAAAJ&hl=zh-CN&oi=ao)<sup>3 ∗ † </sup>, [Ning Liao]()<sup>3 ∗</sup>, [Xiaoxing Hu](https://scholar.google.com/citations?user=zBM8_XkAAAAJ&hl=zh-CN&oi=ao)<sup>4</sup>, [Di Wang](https://scholar.google.com/citations?user=3fThjewAAAAJ&hl=zh-CN&oi=sra)<sup>5, 6</sup>, [Hongruixuan Chen](https://scholar.google.com/citations?user=XOk4Cf0AAAAJ&hl=zh-CN&oi=ao)<sup>7</sup>, Chen Huang<sup>8</sup>, Yiguo He<sup>3</sup>, 

[Yuru Jia](https://scholar.google.com/citations?user=62c9GI0AAAAJ&hl=zh-CN&oi=ao)<sup>9, 10</sup>, Xiaoxing Wang<sup>3</sup>, Yuan Cheng<sup>3</sup>, [Haipeng Wang](https://scholar.google.com/citations?hl=zh-CN&user=Uvrkb7EAAAAJ)<sup>1 ‡</sup>, [Xue Yang](https://scholar.google.com/citations?hl=zh-CN&user=2xTlvV0AAAAJ)<sup>3 ‡</sup>, [Junchi Yan](https://scholar.google.com/citations?hl=zh-CN&user=ga230VoAAAAJ)<sup>3, 2 ‡</sup>

<sup>1</sup> Fudan University, <sup>2</sup> Shanghai Innovation Institute, <sup>3</sup> Shanghai Jiao Tong University, 

<sup>4</sup> Beijing Institute of Technology, <sup>5</sup> Wuhan University, <sup>6</sup> Zhongguancun Academy, 

<sup>7</sup> The University of Tokyo, <sup>8</sup> Sun Yat-sen University, <sup>9</sup> KU Leuven, <sup>10</sup> KTH

<sup>∗</sup> Equal Contribution, <sup>†</sup> Project Lead, <sup>‡ </sup> Corresponding Author 


<a href="https://arxiv.org/abs/2603.12008"><img src="https://img.shields.io/badge/arXiv-2603.12008-brown.svg?logo=arxiv&logoColor=white"></a> 
<img src="https://visitor-badge.laobi.icu/badge?page_id=Cuzyoung.CrossEarth-SAR&left_color=%2363C7E6&right_color=%23CEE75F">  <img src="https://img.shields.io/badge/Updating%3F-yes-green.svg">
<img src="https://img.shields.io/github/stars/VisionXLab/CrossEarth-SAR.svg?logo=github&label=Stars&color=white">

<a href="https://crossearth.cn/"><img src="https://img.shields.io/badge/🌍_Project_Page-E4F578?style=for-the-badge" style="width: 113px;"></a>
<a href="https://huggingface.co/conquer997/CrossEarth-SAR"> <img src="https://img.shields.io/badge/🤗_Hugging_Face-FFD21E?style=for-the-badge" style="width: 115px;"></a>

</div>

__This repository contains the official implementation of [CrossEarth-SAR: A SAR-Centric and Billion-Scale Geospatial Foundation Model for Domain Generalizable Semantic Segmentation].__

<img src="images/crossearthsar.png" width="100%">
<br>
<img src="images/CrossEarth-SAR-overall.png" width="100%">
<br>


# 🔥🔥🔥 News

- [2026/03/12] We have established the CrossEarth series website at [crossearth.cn](https://crossearth.cn/). Please visit and browse through the other excellent papers in this series.
- [2026/03/12] We just release the arxiv paper of CrossEarth-SAR. You can access CrossEarth-SAR at [here](https://arxiv.org/abs/2603.12008).
- [2025/12/07] We are releasing the benchmark collection. Click [here](https://pan.baidu.com/s/1Jhc3yoVkNOLYFezzNjplGg?pwd=CSAR) to get the datasets of benchmarks!
- [2025/12/07] The checkpoints have been uploaded and you can access them in the [huggingface](https://huggingface.co/conquer997/CrossEarth-SAR) badges.
- [2025/12/07] The [training](https://github.com/Cuzyoung/CrossEarth-SAR/tree/main#training-steps) and [inference](https://github.com/Cuzyoung/CrossEarth-SAR/tree/main#inference-steps) code of 22 benchmarks is released at followings.




## Abstract  
Synthetic Aperture Radar (SAR) enables global, all-weather earth observation. However, owing to diverse imaging mechanisms, domain shifts across sensors and regions severely hinder its semantic generalization. To address this, we present CrossEarth-SAR, the first billion-scale SAR vision foundation model built upon a novel physics-guided sparse mixture-of-experts (MoE) architecture incorporating physical descriptors, explicitly designed for cross-domain semantic segmentation. To facilitate large-scale pre-training, we develop CrossEarth-SAR-200K, a weakly and fully supervised dataset that unifies public and private SAR imagery. We also introduce a benchmark suite comprising 22 sub-benchmarks across 8 distinct domain gaps, establishing the first unified standard for domain generalization semantic segmentation on SAR imagery. Extensive experiments demonstrate that CrossEarth-SAR achieves state-of-the-art results on 20 benchmarks, surpassing previous methods by over 10% mIoU on some benchmarks under multi-gap transfer. All code will be publicly available.



## CrossEarth-SAR-200K and Benchmarks  

### __CrossEarth-SAR-200K:__

- CrossEarth-SAR-200K consists of three components: 37K private and 126K public SAR–optical pairs, together with 40K public SAR segmentation samples. Among them, 163K SAR images are assigned pseudo labels generated by applying CrossEarth to their paired optical images. All data are unified under the 7-class LoveDA semantic scheme.
- To the best of our knowledge, CrossEarthSAR-200K is the first large-scale SAR semantic segmentation dataset, and its size surpasses that of the widely used COCO-Stuff benchmark (164K images) for general-purpose semantic segmentation. The scale and diversity of CrossEarthSAR-200K effectively emulate real-world deployment scenarios in which SAR semantic segmentation models are applied across multiple data sources, with imagery collected from 109 regions worldwide. CrossEarthSAR-200K provides a robust foundation for training and evaluation, thereby advancing research in SAR semantic segmentation and image understanding. 

<div align="center">
    <table>
        <tr>
            <td align="center">
                <img src="images/earthmap.png" alt="dual resampler" height="200px">
            </td>
            <td align="center">
                <img src="images/datasets.png" alt="cond gen" height="200px">
            </td>
        </tr>
    </table>
</div>

<!-- <table>
  <tr>
    <td style="width: 50%; padding: 0;">
      <img src="images/earthmap.png" style="width: 100%; height: auto; display: block; object-fit: contain; margin: 0 auto;">
    </td>
    <td style="width: 50%; padding: 0;">
      <img src="images/datasets.png" style="width: 100%; height: auto; display: block; object-fit: contain; margin: 0 auto;">
    </td>
  </tr>
</table> -->


### __Benchmarks:__

- For fair evaluation of generalizability of existing models in SAR modality, we curate benchmarks based on widely-used SAR RS semantic segmentation datasets including AIR-PolSAR-Seg-2.0, DDHR-SK, FUSAR-Map, OpenEarthMap,  SARBuD, and WHU-OPT-SAR, and extend them to DG settings. 
- Our benchmark comprises different tasks across eight compositional domain gaps: (1) Unseen Region; (2) Unseen Polarization; (3) Unseen Complex Number; (4) Unseen Region and Polarization; (5) Unseen Region and Platform; (6) Unseen Region and Microwave Band; (7) Unseen Region, Polarization and Microwave Band; (8) Unseen Region, Platform and Microwave Band.

<p align="center">
  <img src="images/benchmarks.png" width="90%">
</p>



## Results and Visualization  

- Visualizations of predicted segmentation maps on several benchmarks. The experimental results demonstrate that CrossEarth-SAR possesses a strong capacity for SAR remote-sensing domain generalization (SAR RSDG), yielding semantically accurate and visually coherent segmentation predictions across diverse unseen scenarios.
- CrossEarth-SAR achieves SOTA performances on 20 evaluation benchmarks across various segmentation scenes, demonstrating strong generalizability.

<div align="center">
    <table>
        <tr>
            <td align="center">
                <img src="images/results.png" alt="dual resampler" height="330px">
            </td>
            <td align="center">
                <img src="images/radar.png" alt="cond gen" height="330px">
            </td>
        </tr>
    </table>
</div>

<!-- <table>
  <tr>
    <td style="width: 50%; padding: 0;">
      <img src="images/results.png" style="width: 100%; height: auto; display: block; object-fit: contain; margin: 0 auto;">
    </td>
    <td style="width: 50%; padding: 0;">
      <img src="images/radar.png" style="width: 100%; height: auto; display: block; object-fit: contain; margin: 0 auto;">
    </td>
  </tr>
</table> -->



## Environment Requirements:
```bash
conda create -n CrossEarthSAR python = 3.9 -y
conda activate CrossEarthSAR
conda install pytorch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install fsspec
pip install -U openmim
mim install mmengine
mim install "mmcv==2.1.0"
pip install "mmsegmentation>=1.0.0"
pip install "mmdet>=3.0.0"
conda install xformers -c xformers
pip install numpy==1.24.4
pip install ftfy scipy prettytable matplotlib regex timm einops
pip install future tensorboard
```
## Training Steps:

First, download the CPT model weights `crossearthsar_vitl.pth` from the huggingface in the above badges, then place the weights in the `./checkpoint/` directory.

Second, replace the dataset path in `/configs/_base_/datasets/×××.py` (i.e., the line `path/to/datasets...`) with your own directory.

Third, run the training code. (Take VV2F benchmark as an example):

```bash
python tools/train.py configs/CrossEarthSAR_dinov2/CrossEarthSAR_vv2RGB_VV2F.py --work-dir ./work_dirs/...  --cfg-options load_from=./checkpoints/crossearthsar_vitl.pth
```



## Inference Steps:

First, use your own training weight or download the model weights from the huggingface in the above badges.

Second, run the test code. (Take VV2F benchmark as an example):

```bash
python tools/test.py configs/CrossEarthSAR_dinov2/CrossEarthSAR_vv2RGB_VV2F.py ./checkpoints/xxx.pth
```

## CrossEarth-SAR Model Weights

| Model | params (all/activated) | CrossEarth-SAR-200K val |                           download                           |
| :---: | :--------------------: | :---------------------: | :----------------------------------------------------------: |
| ViT-S |       90M / 20M        |         59.06%          | [crossearthsar_vits.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/crossearthsar_vits.pth) |
| ViT-B |       300M / 80M       |         60.79%          | [crossearthsar_vitb.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/crossearthsar_vitb.pth) |
| ViT-L |      1.3B / 300M       |         62.42%          | [crossearthsar_vitl.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/crossearthsar_vitl.pth) |

## Benchmarks Model Weights with Configs

| Domain Gap | Benchmark | Model | Config |
|----------| :----------: |-------| -------|
|Unseen Region|N2S| [Unseen_Region_N2S.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_N2S.pth) | [CrossEarthSAR_bj2shgz_N2S.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_bj2shgz_N2S.py) |
|-  |S2N| [Unseen_Region_S2N.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_S2N.pth) | [CrossEarthSAR_shgz2bj_S2N.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_shgz2bj_S2N.py) |
|-  |K2C| [Unseen_Region_K2C.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_K2C.pth) | [CrossEarthSAR_kr2sd_K2C.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_kr2sd_K2C.py) |
|-  |C2K| [Unseen_Region_C2K.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_C2K.pth) | [CrossEarthSAR_sd2kr_C2K.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_sd2kr_C2K.py) |
|Unseen Polarization  |VV2F| [Unseen_Region_VV2F.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_VV2F.pth) | [CrossEarthSAR_vv2RGB_VV2F.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_vv2RGB_VV2F.py) |
|-  |F2VV| [Unseen_Region_F2VV.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_F2VV.pth) | [CrossEarthSAR_RGB2vv_F2VV.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_RGB2vv_F2VV.py) |
|-|HH2F| [Unseen_Region_HH2F.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_HH2F.pth) | [CrossEarthSAR_hh2RGB_HH2F.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_hh2RGB_HH2F.py) |
|-  |F2HH| [Unseen_Region_F2HH.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_F2HH.pth) | [CrossEarthSAR_RGB2hh_F2HH.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_RGB2hh_F2HH.py) |
|Unseen Complex Values|C(r)2R| [Unseen_Region_Cr2R.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_Cr2R.pth) | [CrossEarthSAR_real2RGB_Cr2R.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_real2RGB_Cr2R.py) |
|-  |R2C(r)| [Unseen_Region_R2Cr.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_R2Cr.pth) | [CrossEarthSAR_RGB2real_R2Cr.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_RGB2real_R2Cr.py) |
|- |C(i)2R| [Unseen_Region_Ci2R.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_Ci2R.pth) | [CrossEarthSAR_imgy2RGB_Ci2R.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_imgy2RGB_Ci2R.py) |
|-|R2C(i)| [Unseen_Region_R2Ci.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_R2Ci.pth) |[CrossEarthSAR_RGB2imgy_R2Ci.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_RGB2imgy_R2Ci.py) |
|Unseen Region and Polarization  |F2A| [Unseen_Region_F2A.pth](https://huggingface.co/conquer997/CrossEarth-SAR/blob/main/Unseen_Region_F2A.pth) | [CrossEarthSAR_fusar_sar2airpolsar_F2A.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_fusar_sar2airpolsar_F2A.py) |
|-|A2F| [Unseen_Region_A2F.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_fusar_airpolsar2sar_A2F.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_fusar_airpolsar2sar_A2F.py) |
|Unseen Region and Platform  |O2D|[Unseen_Region_O2D.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_dfc252ddhr_O2D.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_dfc252ddhr_O2D.py) |
|-  |D2O| [Unseen_Region_D2O.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_ddhr2dfc25_D2O.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_ddhr2dfc25_D2O.py) |
|Unseen Region and Microwave Band  |S2A| [Unseen_Region_S2A.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_sarbud_sar2airpolsar_S2A.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_sarbud_sar2airpolsar_S2A.py) |
|-  |A2S| [Unseen_Region_A2S.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_sarbud_airpolsar2sar_A2S.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_sarbud_airpolsar2sar_A2S.py) |
|Unseen Region, Polarization and Microwave Band  |D2F|[Unseen_Region_D2F.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_fusar_ddhr2sar_D2F.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_fusar_ddhr2sar_D2F.py) |
|-  |F2D| [Unseen_Region_F2D.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_fusar_sar2ddhr_F2D.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_fusar_sar2ddhr_F2D.py) |
|Unseen Region, Platform and Microwave Band  |W2D| [Unseen_Region_W2D.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_whu2ddhr_W2D.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_whu2ddhr_W2D.py) |
|-  |D2W| [Unseen_Region_D2W.pth](https://huggingface.co/conquer997/CrossEarth-SAR/tree/main) | [CrossEarthSAR_ddhr2whu_D2W.py](https://github.com/Cuzyoung/CrossEarth-SAR/blob/main/configs/CrossEarthSAR_dinov2/CrossEarthSAR_ddhr2whu_D2W.py) |

## Todo List

- [x] Release the paper on arXiv.
- [x] Release the 22 SAR RSDG benchmarks.
- [ ] Release the CrossEarth-SAR-200K dataset and Continous Pre-Training code.
- [x] Release the benchmarks fine-tuning training and inference code.
- [x] Release the model weights with configs.

## Citation

If you find CrossEarth-SAR helpful, please consider giving this repo a ⭐ and citing:

```
@article{ye2026crossearth,
  title={CrossEarth-SAR: A SAR-Centric and Billion-Scale Geospatial Foundation Model for Domain Generalizable Semantic Segmentation},
  author={Ye, Ziqi and Gong, Ziyang and Liao, Ning and Hu, Xiaoxing and Wang, Di and Chen, Hongruixuan and Huang, Chen and He, Yiguo and Jia, Yuru and Wang, Xiaoxing and others},
  journal={arXiv preprint arXiv:2603.12008},
  year={2026}
}
@article{gong2025crossearth,
  title={Crossearth: Geospatial vision foundation model for domain generalizable remote sensing semantic segmentation},
  author={Gong, Ziyang and Wei, Zhixiang and Wang, Di and Hu, Xiaoxing and Ma, Xianzheng and Chen, Hongruixuan and Jia, Yuru and Deng, Yupeng and Ji, Zhenming and Zhu, Xiangwei and others},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2025},
  publisher={IEEE}
}
@article{hu2025earth,
  title={Earth-adapter: Bridge the geospatial domain gaps with mixture of frequency adaptation},
  author={Hu, Xiaoxing and Gong, Ziyang and Wang, Yupei and Jia, Yuru and Lin, Fei and Gao, Dexiang and An, Ke and Han, Jianhong and Sun, Zhuoran and Luo, Gen and others},
  journal={arXiv preprint arXiv:2504.06220},
  year={2025}
}
@article{cao2025crossearth,
  title={CrossEarth-Gate: Fisher-Guided Adaptive Tuning Engine for Efficient Adaptation of Cross-Domain Remote Sensing Semantic Segmentation},
  author={Cao, Shilei and Gong, Ziyang and Lin, Hehai and Liu, Yang and Cheng, Jiashun and Hu, Xiaoxing and Liang, Haoyuan and Li, Guowen and Qin, Chengwei and Cheng, Hong and others},
  journal={arXiv preprint arXiv:2511.20302},
  year={2025}
}
```



