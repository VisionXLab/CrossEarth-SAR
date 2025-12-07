whu_sar_type = "WhuDataset"
whu_sar_root = "/path/to/datasets/whu-opt-sar/whu-opt-sar2DDHRNET-shandong"
whu_sar_crop_size = (512,512)
whu_sar_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=whu_sar_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
whu_sar_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_whu_sar = dict(
    type=whu_sar_type,
    data_root=whu_sar_root,
    data_prefix=dict(
        img_path="img_dir/train",
        seg_map_path="ann_dir/train",
    ),
    pipeline=whu_sar_train_pipeline,
)
val_whu_sar = dict(
    type=whu_sar_type,
    data_root=whu_sar_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=whu_sar_test_pipeline,
)
test_whu_sar = dict(
    type=whu_sar_type,
    data_root=whu_sar_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=whu_sar_test_pipeline,
)
