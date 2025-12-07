
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset

@DATASETS.register_module()
class DFC25Dataset(BaseSegDataset):
    METAINFO = dict(classes =['farmland', 'greenery', 'roads', 'buildings', 'water', 'others'],
    palette =[(0,0,255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0), (255, 255, 255)])
   
    def __init__(self, **kwargs):
        super(DFC25Dataset, self).__init__(
            img_suffix='.tif',
            seg_map_suffix='.tif',
            # split=None,
            reduce_zero_label=False,
            **kwargs)