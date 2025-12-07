
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset

@DATASETS.register_module()
class AirpolSARSegDataset(BaseSegDataset):
    METAINFO = dict(classes =['water', 'vegetation', 'ground', 'road', 'building', 'mountain'],
    palette =[(0,0,255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0), (255, 0, 255)])
   
    def __init__(self, **kwargs):
        super(AirpolSARSegDataset, self).__init__(
            img_suffix='.tiff',
            seg_map_suffix='.tiff',
            # split=None,
            reduce_zero_label=False,
            **kwargs)