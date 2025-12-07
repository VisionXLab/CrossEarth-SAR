
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset

@DATASETS.register_module()
class SARBuDDataset(BaseSegDataset):
    METAINFO = dict(classes =['other', 'buildings'],
    palette =[(0,0,0), (255, 255, 255)])
   
    def __init__(self, **kwargs):
        super(SARBuDDataset, self).__init__(
            img_suffix='.tif',
            seg_map_suffix='.tif',
            # split=None,
            reduce_zero_label=False,
            **kwargs)