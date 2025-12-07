ddhrnet_shandong_2FUSAR_type = "FUSARMapDataset"
ddhrnet_shandong_2FUSAR_root = "/path/to/datasets/FUSAR-Map/DDHRshandong_toFUSAR"
ddhrnet_shandong_2FUSAR_crop_size = (512,512)
ddhrnet_shandong_2FUSAR_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=ddhrnet_shandong_2FUSAR_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
ddhrnet_shandong_2FUSAR_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_ddhrnet_shandong_2FUSAR = dict(
    type=ddhrnet_shandong_2FUSAR_type,
    data_root=ddhrnet_shandong_2FUSAR_root,
    data_prefix=dict(
        img_path="img_dir/train",
        seg_map_path="ann_dir/train",
    ),
    pipeline=ddhrnet_shandong_2FUSAR_train_pipeline,
)
val_ddhrnet_shandong_2FUSAR = dict(
    type=ddhrnet_shandong_2FUSAR_type,
    data_root=ddhrnet_shandong_2FUSAR_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=ddhrnet_shandong_2FUSAR_test_pipeline,
)
test_ddhrnet_shandong_2FUSAR = dict(
    type=ddhrnet_shandong_2FUSAR_type,
    data_root=ddhrnet_shandong_2FUSAR_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=ddhrnet_shandong_2FUSAR_test_pipeline,
)
