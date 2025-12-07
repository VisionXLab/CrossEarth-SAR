
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset

@DATASETS.register_module()
class AirpolSARSegDatasetBJ(BaseSegDataset):
    METAINFO = dict(classes =['water', 'vegetation', 'ground', 'road', 'building'],
    palette =[(0,0,255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0)])
   
    def __init__(self, **kwargs):
        super(AirpolSARSegDatasetBJ, self).__init__(
            img_suffix='.tiff',
            seg_map_suffix='.tiff',
            # split=None,
            reduce_zero_label=False,
            ignore_index=255,  # 添加这一行，设置忽略标签为255
            **kwargs)