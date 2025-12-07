airpolsar_2sarbud_type = "SARBuDDataset"
airpolsar_2sarbud_root = "/path/to/datasets/SARBuD1.0/AIR-PolarSAR-Seg2.0_toSARBuD"
airpolsar_2sarbud_crop_size = (512,512)
airpolsar_2sarbud_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=airpolsar_2sarbud_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
airpolsar_2sarbud_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_airpolsar_2sarbud = dict(
    type=airpolsar_2sarbud_type,
    data_root=airpolsar_2sarbud_root,
    data_prefix=dict(
        img_path="img_dir/train",
        seg_map_path="ann_dir/train",
    ),
    pipeline=airpolsar_2sarbud_train_pipeline,
)
val_airpolsar_2sarbud = dict(
    type=airpolsar_2sarbud_type,
    data_root=airpolsar_2sarbud_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=airpolsar_2sarbud_test_pipeline,
)
test_airpolsar_2sarbud = dict(
    type=airpolsar_2sarbud_type,
    data_root=airpolsar_2sarbud_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=airpolsar_2sarbud_test_pipeline,
)
