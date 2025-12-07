airpolsar_beijing_type = "AirpolSARSegDatasetBJ"
airpolsar_beijing_root = "/path/to/datasets/AIR-PolarSAR-Seg-2.0"
airpolsar_beijing_crop_size = (512,512)
airpolsar_beijing_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=airpolsar_beijing_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
airpolsar_beijing_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_airpolsar_beijing = dict(
    type=airpolsar_beijing_type,
    data_root=airpolsar_beijing_root,
    data_prefix=dict(
        img_path="traindata/train/image_Beijing",
        seg_map_path="traindata/train/gt_Beijing",
    ),
    pipeline=airpolsar_beijing_train_pipeline,
)
val_airpolsar_beijing = dict(
    type=airpolsar_beijing_type,
    data_root=airpolsar_beijing_root,
    data_prefix=dict(
        img_path="testdata/val/image_Beijing",
        seg_map_path="testdata/val/gt_Beijing",
    ),
    pipeline=airpolsar_beijing_test_pipeline,
)
test_airpolsar_beijing = dict(
    type=airpolsar_beijing_type,
    data_root=airpolsar_beijing_root,
    data_prefix=dict(
        img_path="testdata/val/image_Beijing",
        seg_map_path="testdata/val/gt_Beijing",
    ),
    pipeline=airpolsar_beijing_test_pipeline,
)
