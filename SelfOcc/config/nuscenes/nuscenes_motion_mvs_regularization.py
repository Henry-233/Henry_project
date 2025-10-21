# Example configuration with motion-mvs-regularization features
# This config demonstrates how to use the new stabilization techniques

# Base configuration
_base_ = [
    '../_base_/datasets/nuscenes_dataset.py',
    '../_base_/models/tpvformer.py',
    '../_base_/schedules/cyclic_20e.py',
    '../_base_/default_runtime.py'
]

# Model configuration
model = dict(
    type='TPVFormer',
    img_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='caffe',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    img_neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_output',
        num_outs=4,
        relu_before_extra_convs=True),
    pts_bbox_head=dict(
        type='TPVFormerHead',
        num_classes=18,
        in_channels=256,
        num_query=900,
        num_feat_levels=4,
        with_box_refine=True,
        as_two_stage=True,
        transformer=dict(
            type='TPVFormerTransformer',
            num_feature_levels=4,
            encoder=dict(
                type='TPVFormerEncoder',
                num_layers=6,
                pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                num_points_in_pillar=4,
                return_intermediate_attrs=True,
                transformerlayers=dict(
                    type='TPVFormerLayer',
                    attn_cfgs=[
                        dict(type='TPVFormerAttention',
                             embed_dims=256,
                             num_heads=8,
                             dropout=0.1,
                             pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                             num_points_in_pillar=4),
                        dict(type='TPVFormerAttention',
                             embed_dims=256,
                             num_heads=8,
                             dropout=0.1,
                             pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                             num_points_in_pillar=4),
                        dict(type='TPVFormerAttention',
                             embed_dims=256,
                             num_heads=8,
                             dropout=0.1,
                             pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                             num_points_in_pillar=4)
                    ],
                    feedforward_channels=1024,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm'))),
            decoder=dict(
                type='TPVFormerDecoder',
                num_layers=6,
                return_intermediate=True,
                transformerlayers=dict(
                    type='TPVFormerLayer',
                    attn_cfgs=[
                        dict(type='TPVFormerAttention',
                             embed_dims=256,
                             num_heads=8,
                             dropout=0.1,
                             pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                             num_points_in_pillar=4),
                        dict(type='TPVFormerAttention',
                             embed_dims=256,
                             num_heads=8,
                             dropout=0.1,
                             pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                             num_points_in_pillar=4)
                    ],
                    feedforward_channels=1024,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')))),
        bbox_coder=dict(
            type='TPVFormerBBoxCoder',
            num_classes=18,
            code_size=7,
            pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
            voxel_size=[0.2, 0.2, 0.2]),
        positional_encoding=dict(
            type='TPVFormerPositionalEncoding',
            num_feats=128,
            normalize=True),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.25),
        loss_iou=dict(type='GIoULoss', loss_weight=0.0)),
    train_cfg=dict(
        pts=dict(
            grid_size=[512, 512, 1],
            voxel_size=[0.2, 0.2, 0.2],
            point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
            out_size_factor=4,
            assigner=dict(
                type='TPVFormerAssigner',
                cls_cost=dict(type='FocalLossCost', weight=2.0),
                reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
                iou_cost=dict(type='IoUCost', weight=0.0),
                pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]))),
    test_cfg=dict(pts=dict(use_rotate_nms=True, nms_across_levels=False, nms_pre=1000, nms_thr=0.2, score_thr=0.0, min_bbox_size=0, max_per_img=500)))

# Dataset configuration
dataset_type = 'NuScenesDataset'
data_root = 'data/nuscenes/'
file_client_args = dict(backend='disk')

# Training configuration
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='ObjectRangeFilter', point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]),
    dict(type='ObjectNameFilter', classes=['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                                         'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='DefaultFormatBundle3D', class_names=['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                                                   'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']),
    dict(type='Collect3D', keys=['gt_bboxes_3d', 'gt_labels_3d', 'img'])
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='DefaultFormatBundle3D', class_names=['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                                                   'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']),
    dict(type='Collect3D', keys=['img'])
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'nuscenes_infos_train.pkl',
        pipeline=train_pipeline,
        classes=['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'],
        modality=dict(use_lidar=False, use_camera=True),
        test_mode=False,
        use_valid_flag=True,
        box_type_3d='LiDAR'),
    val=dict(type=dataset_type,
             data_root=data_root,
             ann_file=data_root + 'nuscenes_infos_val.pkl',
             pipeline=test_pipeline,
             classes=['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                     'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'],
             modality=dict(use_lidar=False, use_camera=True)),
    test=dict(type=dataset_type,
              data_root=data_root,
              ann_file=data_root + 'nuscenes_infos_val.pkl',
              pipeline=test_pipeline,
              classes=['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                      'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'],
              modality=dict(use_lidar=False, use_camera=True)))

# Optimizer configuration
optimizer = dict(type='AdamW', lr=2e-4, weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))

# Learning rate configuration
lr_config = dict(
    policy='cyclic',
    target_ratio=(10, 1e-4),
    cyclic_times=1,
    step_ratio_up=0.4,
)

# Training schedule
runner = dict(type='EpochBasedRunner', max_epochs=20)
checkpoint_config = dict(interval=1)
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')
    ])

# Evaluation configuration
evaluation = dict(interval=1, pipeline=test_pipeline)

# Additional configurations for new features
# Motion/Static Masking
use_motion_mask = True
mask_source = 'flow'  # or 'sem'
lambda_flow = 0.1

# Temporal Curriculum Learning
temporal_gap_schedule = "1,1,2,2,3"

# Two-Stage MVS
two_stage_mvs = True
coarse_samples = 64
fine_samples = 64

# Occupancy Regularizations
sparsity_by_distance = True
sparsity_alpha = 0.5
narrowband_eikonal = True
eikonal_band = 0.05

# Training Optimizations
amp = True
grad_checkpoint = True

# Optional features
cache_deformable_sampling = False
sem_consistency = False
occ_flow_head = False
