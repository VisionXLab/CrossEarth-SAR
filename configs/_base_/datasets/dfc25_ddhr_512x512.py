dfc25_ddhr_type = "DFC25Dataset"
dfc25_ddhr_root = "/path/to/datasets/DFC25/DDHR2DFC"
dfc25_ddhr_crop_size = (512,512)
dfc25_ddhr_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=dfc25_ddhr_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
dfc25_ddhr_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_dfc25_ddhr = dict(
    type=dfc25_ddhr_type,
    data_root=dfc25_ddhr_root,
    data_prefix=dict(
        img_path="img_dir/train",
        seg_map_path="ann_dir/train",
    ),
    pipeline=dfc25_ddhr_train_pipeline,
)
val_dfc25_ddhr = dict(
    type=dfc25_ddhr_type,
    data_root=dfc25_ddhr_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=dfc25_ddhr_test_pipeline,
)
test_dfc25_ddhr = dict(
    type=dfc25_ddhr_type,
    data_root=dfc25_ddhr_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=dfc25_ddhr_test_pipeline,
)
