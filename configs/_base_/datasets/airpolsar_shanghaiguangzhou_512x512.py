airpolsar_shanghaiguangzhou_type = "AirpolSARSegDatasetBJ"
airpolsar_shanghaiguangzhou_root = "/path/to/datasets/AIR-PolarSAR-Seg-2.0"
airpolsar_shanghaiguangzhou_crop_size = (512,512)
airpolsar_shanghaiguangzhou_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=airpolsar_shanghaiguangzhou_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
airpolsar_shanghaiguangzhou_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_airpolsar_shanghaiguangzhou = dict(
    type=airpolsar_shanghaiguangzhou_type,
    data_root=airpolsar_shanghaiguangzhou_root,
    data_prefix=dict(
        img_path="traindata/train/image_ShanghaiGuangzhou",
        seg_map_path="traindata/train/gt_ShanghaiGuangzhou",
    ),
    pipeline=airpolsar_shanghaiguangzhou_train_pipeline,
)
val_airpolsar_shanghaiguangzhou = dict(
    type=airpolsar_shanghaiguangzhou_type,
    data_root=airpolsar_shanghaiguangzhou_root,
    data_prefix=dict(
        img_path="testdata/val/image_ShanghaiGuangzhou",
        seg_map_path="testdata/val/gt_ShanghaiGuangzhou",
    ),
    pipeline=airpolsar_shanghaiguangzhou_test_pipeline,
)
test_airpolsar_shanghaiguangzhou = dict(
    type=airpolsar_shanghaiguangzhou_type,
    data_root=airpolsar_shanghaiguangzhou_root,
    data_prefix=dict(
        img_path="testdata/val/image_ShanghaiGuangzhou",
        seg_map_path="testdata/val/image_ShanghaiGuangzhou",
    ),
    pipeline=airpolsar_shanghaiguangzhou_test_pipeline,
)
