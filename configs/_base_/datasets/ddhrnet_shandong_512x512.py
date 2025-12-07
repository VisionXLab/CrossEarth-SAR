ddhrnet_shandong_type = "DDHRNetDataset"
ddhrnet_shandong_root = "/path/to/datasets/DDHRNet-DATA/shandong"
ddhrnet_shandong_crop_size = (512,512)
ddhrnet_shandong_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=ddhrnet_shandong_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
ddhrnet_shandong_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_ddhrnet_shandong = dict(
    type=ddhrnet_shandong_type,
    data_root=ddhrnet_shandong_root,
    data_prefix=dict(
        img_path="img_dir/train",
        seg_map_path="ann_dir/train",
    ),
    pipeline=ddhrnet_shandong_train_pipeline,
)
val_ddhrnet_shandong = dict(
    type=ddhrnet_shandong_type,
    data_root=ddhrnet_shandong_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=ddhrnet_shandong_test_pipeline,
)
test_ddhrnet_shandong = dict(
    type=ddhrnet_shandong_type,
    data_root=ddhrnet_shandong_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=ddhrnet_shandong_test_pipeline,
)
