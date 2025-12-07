airpolsar_imgy_type = "AirpolSARSegDataset"
airpolsar_imgy_root = "/path/to/datasets/AIR-PolarSAR-Seg-2.0"
airpolsar_imgy_crop_size = (512,512)
airpolsar_imgy_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=airpolsar_imgy_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
airpolsar_imgy_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_airpolsar_imgy = dict(
    type=airpolsar_imgy_type,
    data_root=airpolsar_imgy_root,
    data_prefix=dict(
        img_path="traindata/train/image_imgy",
        seg_map_path="traindata/train/gt",
    ),
    pipeline=airpolsar_imgy_train_pipeline,
)
val_airpolsar_imgy = dict(
    type=airpolsar_imgy_type,
    data_root=airpolsar_imgy_root,
    data_prefix=dict(
        img_path="testdata/val/image_imgy",
        seg_map_path="testdata/val/gt",
    ),
    pipeline=airpolsar_imgy_test_pipeline,
)
test_airpolsar_imgy = dict(
    type=airpolsar_imgy_type,
    data_root=airpolsar_imgy_root,
    data_prefix=dict(
        img_path="testdata/val/image_imgy",
        seg_map_path="testdata/val/gt",
    ),
    pipeline=airpolsar_imgy_test_pipeline,
)
