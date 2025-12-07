ddhrnet_korea_type = "DDHRNetDataset"
ddhrnet_korea_root = "/path/to/datasets/DDHRNet-DATA/korea"
ddhrnet_korea_crop_size = (512,512)
ddhrnet_korea_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=ddhrnet_korea_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
ddhrnet_korea_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_ddhrnet_korea = dict(
    type=ddhrnet_korea_type,
    data_root=ddhrnet_korea_root,
    data_prefix=dict(
        img_path="img_dir/train",
        seg_map_path="ann_dir/train",
    ),
    pipeline=ddhrnet_korea_train_pipeline,
)
val_ddhrnet_korea = dict(
    type=ddhrnet_korea_type,
    data_root=ddhrnet_korea_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=ddhrnet_korea_test_pipeline,
)
test_ddhrnet_korea = dict(
    type=ddhrnet_korea_type,
    data_root=ddhrnet_korea_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=ddhrnet_korea_test_pipeline,
)
