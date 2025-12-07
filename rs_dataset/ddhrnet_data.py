
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset

@DATASETS.register_module()
class DDHRNetDataset(BaseSegDataset):
    METAINFO = dict(classes =['farmland', 'greenery', 'roads', 'buildings', 'water', 'others'],
    palette =[(0,0,255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0), (255, 255, 255)])
   
    def __init__(self, **kwargs):
        super(DDHRNetDataset, self).__init__(
            img_suffix='.jpg',
            seg_map_suffix='.png',
            # split=None,
            reduce_zero_label=False,
            **kwargs)