fusar_2sarbud_type = "SARBuDDataset"
fusar_2sarbud_root = "/path/to/datasets/SARBuD1.0/FUSAR-Map-buildings"
fusar_2sarbud_crop_size = (512,512)
fusar_2sarbud_train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=False),
    dict(type="Resize", scale=(512,512)),
    dict(type="RandomCrop", crop_size=fusar_2sarbud_crop_size, cat_max_ratio=0.75),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]
fusar_2sarbud_test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512,512), keep_ratio=True),
    # add loading annotation after ``Resize`` because ground truth
    # does not need to do resize data transform
    dict(type="LoadAnnotations",reduce_zero_label=False),
    dict(type="PackSegInputs"),
]
train_fusar_2sarbud = dict(
    type=fusar_2sarbud_type,
    data_root=fusar_2sarbud_root,
    data_prefix=dict(
        img_path="img_dir/train",
        seg_map_path="ann_dir/train",
    ),
    pipeline=fusar_2sarbud_train_pipeline,
)
val_fusar_2sarbud = dict(
    type=fusar_2sarbud_type,
    data_root=fusar_2sarbud_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=fusar_2sarbud_test_pipeline,
)
test_fusar_2sarbud = dict(
    type=fusar_2sarbud_type,
    data_root=fusar_2sarbud_root,
    data_prefix=dict(
        img_path="img_dir/val",
        seg_map_path="ann_dir/val",
    ),
    pipeline=fusar_2sarbud_test_pipeline,
)
