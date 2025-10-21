import time, argparse, os.path as osp, os
import torch, numpy as np
import torch.distributed as dist
from copy import deepcopy

import mmcv
from mmengine import Config
from mmengine.runner import set_random_seed
from mmengine.optim import build_optim_wrapper
from mmengine.logging import MMLogger
from mmengine.utils import symlink
from mmseg.models import build_segmentor
from timm.scheduler import CosineLRScheduler, MultiStepLRScheduler

import warnings
warnings.filterwarnings("ignore")

def pass_print(*args, **kwargs):
    pass

def main(local_rank, args):
    # global settings
    set_random_seed(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    # load config
    cfg = Config.fromfile(args.py_config)
    cfg.work_dir = args.work_dir

    # init DDP
    if args.gpus > 1:
        distributed = True
        ip = os.environ.get("MASTER_ADDR", "127.0.0.1")
        port = os.environ.get("MASTER_PORT", "20506")
        hosts = int(os.environ.get("WORLD_SIZE", 1))  # number of nodes
        rank = int(os.environ.get("RANK", 0))  # node id
        gpus = torch.cuda.device_count()  # gpus per node
        print(f"tcp://{ip}:{port}")
        dist.init_process_group(
            backend="nccl", init_method=f"tcp://{ip}:{port}", 
            world_size=hosts * gpus, rank=rank * gpus + local_rank)
        world_size = dist.get_world_size()
        cfg.gpu_ids = range(world_size)
        torch.cuda.set_device(local_rank)

        if local_rank != 0:
            import builtins
            builtins.print = pass_print
    else:
        distributed = False
        world_size = 1
    
    if local_rank == 0:
        # from torch.utils.tensorboard import SummaryWriter
        os.makedirs(args.work_dir, exist_ok=True)
        cfg.dump(osp.join(args.work_dir, osp.basename(args.py_config)))
        # writer = SummaryWriter(log_dir=osp.join(args.work_dir, 'tf'))
        from utils.tb_wrapper import WrappedTBWriter
        writer = WrappedTBWriter('selfocc', log_dir=osp.join(args.work_dir, 'tf'))
        WrappedTBWriter._instance_dict['selfocc'] = writer
    else:
        writer = None
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(args.work_dir, f'{timestamp}.log')
    logger = MMLogger('selfocc', log_file=log_file)
    MMLogger._instance_dict['selfocc'] = logger
    logger.info(f'Config:\n{cfg.pretty_text}')

    # build model
    import model
    from dataset import get_dataloader
    from loss import OPENOCC_LOSS
    from utils.feat_tools import multi2single_scale

    my_model = build_segmentor(cfg.model)
    my_model.init_weights()
    n_parameters = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
    logger.info(f'Number of params: {n_parameters}')
    if distributed:
        if cfg.get('syncBN', True):
            my_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(my_model)
            logger.info('converted sync bn.')

        find_unused_parameters = cfg.get('find_unused_parameters', False)
        ddp_model_module = torch.nn.parallel.DistributedDataParallel
        my_model = ddp_model_module(
            my_model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
        raw_model = my_model.module
    else:
        my_model = my_model.cuda()
        raw_model = my_model
    logger.info('done ddp model')

    if args.dataset == 'nuscenes' and cfg.get('sem', False):
        from utils.openseed_utils import build_openseed_model, forward_openseed_model
        openseed_model = build_openseed_model()

    train_dataset_loader, val_dataset_loader = get_dataloader(
        cfg.train_dataset_config,
        cfg.val_dataset_config,
        cfg.train_wrapper_config,
        cfg.val_wrapper_config,
        cfg.train_loader,
        cfg.val_loader,
        cfg.nusc,
        dist=distributed,
        iter_resume=args.iter_resume)

    # get optimizer, loss, scheduler
    optimizer = build_optim_wrapper(my_model, cfg.optimizer)
    # cfg.loss.update({'writer': writer})
    loss_func = OPENOCC_LOSS.build(cfg.loss).cuda()
    
    # Initialize temporal curriculum and two-stage MVS
    temporal_curriculum = None
    two_stage_sampler = None
    adaptive_ray_sampler = None
    
    if args.temporal_gap_schedule:
        from utils.temporal_mvs import TemporalCurriculum
        temporal_curriculum = TemporalCurriculum(args.temporal_gap_schedule)
    
    if args.two_stage_mvs:
        from utils.temporal_mvs import TwoStageMVSSampler
        two_stage_sampler = TwoStageMVSSampler(args.coarse_samples, args.fine_samples)
    
    if args.amp:
        from utils.temporal_mvs import AdaptiveRaySampler
        adaptive_ray_sampler = AdaptiveRaySampler()
    
    # Initialize AMP and gradient checkpointing
    scaler = None
    if args.amp:
        scaler = torch.cuda.amp.GradScaler()
    
    # Apply gradient checkpointing to model if enabled
    if args.grad_checkpoint:
        from utils.gradient_checkpointing import enable_checkpointing_for_training
        enable_checkpointing_for_training(raw_model, enable=True, strategy='selective')
    
    # Apply deformable sampling cache if enabled
    if args.cache_deformable_sampling:
        from utils.deformable_cache import apply_deformable_caching
        apply_deformable_caching(raw_model, cache_enabled=True, cache_max_size=1000)
    
    # Initialize semantic consistency filter if enabled
    semantic_consistency_pipeline = None
    if args.sem_consistency:
        from data.sem_label import SemanticConsistencyPipeline
        semantic_consistency_pipeline = SemanticConsistencyPipeline()
    
    # Initialize occupancy flow head if enabled
    occupancy_flow_head = None
    if args.occ_flow_head:
        from model.heads import create_occupancy_flow_head
        occupancy_flow_head = create_occupancy_flow_head(
            in_channels=256,  # Adjust based on your feature dimensions
            hidden_channels=128,
            flow_weight=0.1,
            consistency_weight=0.5
        ).cuda()
    max_num_epochs = cfg.max_epochs
    if cfg.get('multisteplr', False):
        scheduler = MultiStepLRScheduler(
            optimizer,
            **cfg.multisteplr_config
        )
    else:
        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=len(train_dataset_loader) * max_num_epochs,
            lr_min=1e-6,
            warmup_t=cfg.get('warmup_iters', 500),
            warmup_lr_init=1e-6,
            t_in_epochs=False)
    # Use CLI argument for AMP instead of config
    amp = args.amp
    if amp:
        if scaler is None:  # Only create if not already created
            scaler = torch.cuda.amp.GradScaler()
        os.environ['amp'] = 'true'
    else:
        os.environ['amp'] = 'false'
    
    # resume and load
    epoch = 0
    global_iter = 0
    last_iter = 0

    cfg.resume_from = ''
    if osp.exists(osp.join(args.work_dir, 'latest.pth')):
        cfg.resume_from = osp.join(args.work_dir, 'latest.pth')
    if args.resume_from:
        cfg.resume_from = args.resume_from
    
    logger.info('resume from: ' + cfg.resume_from)
    logger.info('work dir: ' + args.work_dir)

    if cfg.resume_from and osp.exists(cfg.resume_from):
        map_location = 'cpu'
        ckpt = torch.load(cfg.resume_from, map_location=map_location)
        print(raw_model.load_state_dict(ckpt['state_dict'], strict=False))
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        epoch = ckpt['epoch']
        global_iter = ckpt['global_iter']
        last_iter = ckpt['last_iter'] if 'last_iter' in ckpt else 0
        if hasattr(train_dataset_loader.sampler, 'set_last_iter'):
            train_dataset_loader.sampler.set_last_iter(last_iter)
        print(f'successfully resumed from epoch {epoch}')
    elif cfg.load_from:
        ckpt = torch.load(cfg.load_from, map_location='cpu')
        if 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        else:
            state_dict = ckpt
        print(raw_model.load_state_dict(state_dict, strict=False))
        
    # training
    print_freq = cfg.print_freq
    first_run = True
    grad_accumulation = args.gradient_accumulation
    # assert grad_accumulation * world_size == 8
    grad_norm = 0
    if args.depth_metric:
        from utils.metric_util import DepthMetric
        if args.dataset == 'kitti':
            camera_names = ['front']
        elif args.dataset == 'nuscenes':
            camera_names = ['front', 'front_right', 'front_left', \
                            'back',  'back_left',   'back_right']
        depth_metric = DepthMetric(
            camera_names=camera_names).cuda()
        depth_metric._reset()

    while epoch < max_num_epochs:
        my_model.train()
        os.environ['eval'] = 'false'
        if hasattr(train_dataset_loader.sampler, 'set_epoch'):
            train_dataset_loader.sampler.set_epoch(epoch)
        
        # Update temporal curriculum epoch
        if temporal_curriculum is not None:
            temporal_curriculum.update_epoch(epoch)
        loss_list = []
        time.sleep(10)
        data_time_s = time.time()
        time_s = time.time()
        for i_iter, (
            input_imgs, curr_imgs, prev_imgs, next_imgs, color_imgs, 
            img_metas, curr_aug, prev_aug, next_aug) in enumerate(train_dataset_loader):
            if first_run:
                i_iter = i_iter + last_iter
            
            input_imgs = input_imgs.cuda()
            curr_imgs = curr_imgs.cuda()
            prev_imgs = prev_imgs.cuda()
            next_imgs = next_imgs.cuda()
            color_imgs = color_imgs.cuda()
            data_time_e = time.time()

            # Handle CUDA OOM with dynamic NUM_RAYS adjustment
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    with torch.cuda.amp.autocast(amp):
                        # forward + backward + optimize                
                        if args.dataset == 'nuscenes' and cfg.get('sem', False):
                            sem_map = forward_openseed_model(openseed_model, curr_imgs[0] * 256., cfg.img_size)
                            img_metas[0].update({'sem': sem_map})
                        
                        curr_feats, prev_feats, next_feats = curr_imgs, prev_imgs, next_imgs

                        result_dict = my_model(
                            imgs=input_imgs, metas=img_metas, global_iter=global_iter)
                    break  # Success, exit retry loop
                except torch.cuda.OutOfMemoryError as e:
                    if attempt < max_retries - 1:
                        torch.cuda.empty_cache()
                        if adaptive_ray_sampler is not None:
                            adaptive_ray_sampler.reduce_num_rays()
                        print(f"CUDA OOM on attempt {attempt + 1}, retrying with reduced NUM_RAYS...")
                        continue
                    else:
                        raise e

                loss_input = {
                    'curr_imgs': curr_imgs,
                    'prev_imgs': prev_imgs,
                    'next_imgs': next_imgs,
                    'curr_feats': curr_feats,
                    'prev_feats': prev_feats,
                    'next_feats': next_feats,
                    'metas': img_metas,
                    'color_imgs': color_imgs,
                }
                for loss_input_key, loss_input_val in cfg.loss_input_convertion.items():
                    loss_input.update({
                        loss_input_key: result_dict[loss_input_val]})
                
                # Apply semantic consistency filtering if enabled
                if args.sem_consistency and semantic_consistency_pipeline is not None:
                    # Process semantic labels for consistency
                    if 'semantic' in loss_input and loss_input['semantic'] is not None:
                        semantic_maps = loss_input['semantic']
                        camera_ids = [f'cam_{i}' for i in range(len(semantic_maps))]
                        timestamps = [global_iter] * len(semantic_maps)  # Use global_iter as timestamp
                        
                        # Apply consistency filtering
                        filtered_semantic = semantic_consistency_pipeline.process_semantic_labels(
                            semantic_maps, camera_ids, timestamps
                        )
                        loss_input['semantic'] = filtered_semantic
                        
                        # Log consistency stats
                        if i_iter % print_freq == 0:
                            consistency_stats = semantic_consistency_pipeline.get_consistency_stats(
                                semantic_maps, camera_ids, timestamps
                            )
                            logger.info(f'Semantic consistency rate: {consistency_stats["consistency_rate"]:.3f}')
                
                # Apply motion masking if enabled
                if args.use_motion_mask:
                    from utils.motion_mask import get_motion_mask, compute_flow_consistency_loss
                    
                    # Get motion mask
                    motion_batch = {
                        'img': curr_imgs,
                        'img_tprime': next_imgs,
                        'flow': loss_input.get('flow', None),
                        'semantic': loss_input.get('semantic', None)
                    }
                    motion_mask = get_motion_mask(motion_batch, args.mask_source)
                    
                    # Compute base loss
                    base_loss, loss_dict = loss_func(loss_input)
                    
                    # Apply motion masking to depth and RGB losses
                    static_mask = 1.0 - motion_mask
                    masked_loss = static_mask * base_loss
                    
                    # Add flow consistency loss for motion regions
                    if args.lambda_flow > 0 and 'flow' in motion_batch and motion_batch['flow'] is not None:
                        flow_loss = compute_flow_consistency_loss(
                            curr_imgs, next_imgs, motion_batch['flow'], motion_mask
                        )
                        total_loss = masked_loss.mean() + args.lambda_flow * flow_loss
                        loss_dict['flow_consistency'] = flow_loss.item()
                    else:
                        total_loss = masked_loss.mean()
                    
                    loss_dict['motion_mask_mean'] = motion_mask.mean().item()
                    loss_dict['static_mask_mean'] = static_mask.mean().item()
                    loss = total_loss
                else:
                    loss, loss_dict = loss_func(loss_input)
                
                # Apply occupancy regularizations
                if args.sparsity_by_distance or args.narrowband_eikonal:
                    from loss.occupancy_losses import DistanceWeightedSparsityLoss, NarrowbandEikonalLoss
                    
                    # Add distance-weighted sparsity if enabled
                    if args.sparsity_by_distance and 'sdf' in loss_input and 'depth_z' in loss_input:
                        sparsity_loss_fn = DistanceWeightedSparsityLoss(alpha=args.sparsity_alpha)
                        sparsity_loss = sparsity_loss_fn(loss_input)
                        loss = loss + sparsity_loss
                        loss_dict['distance_weighted_sparsity'] = sparsity_loss.item()
                    
                    # Add narrowband eikonal if enabled
                    if args.narrowband_eikonal and 'sdf' in loss_input and 'eik_grad' in loss_input:
                        eikonal_loss_fn = NarrowbandEikonalLoss(band_width=args.eikonal_band)
                        eikonal_loss = eikonal_loss_fn(loss_input)
                        loss = loss + eikonal_loss
                        loss_dict['narrowband_eikonal'] = eikonal_loss.item()
                
                # Apply occupancy flow head if enabled
                if args.occ_flow_head and occupancy_flow_head is not None:
                    # Extract occupancy features and compute flow
                    if 'occupancy_features' in result_dict:
                        occupancy_features = result_dict['occupancy_features']
                        occupancy_t = loss_input.get('occupancy_t', None)
                        occupancy_tprime = loss_input.get('occupancy_tprime', None)
                        
                        if occupancy_t is not None and occupancy_tprime is not None:
                            flow_results = occupancy_flow_head(
                                occupancy_features, occupancy_t, occupancy_tprime
                            )
                            
                            # Add flow losses
                            flow_losses = flow_results['flow_losses']
                            flow_total_loss = flow_losses['total']
                            loss = loss + flow_total_loss
                            
                            # Log individual flow losses
                            for loss_name, loss_value in flow_losses.items():
                                loss_dict[f'flow_{loss_name}'] = loss_value.item()
                            
                            # Store flow prediction for visualization
                            result_dict['flow_prediction'] = flow_results['flow_prediction']

                loss = loss / grad_accumulation
            if not amp:
                loss.backward()
                if (global_iter + 1) % grad_accumulation == 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(my_model.parameters(), cfg.grad_max_norm)
                    optimizer.step()
                    optimizer.zero_grad()
            else:
                scaler.scale(loss).backward()
                if (global_iter + 1) % grad_accumulation == 0:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(my_model.parameters(), cfg.grad_max_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

            loss_list.append(loss.detach().cpu().item())
            scheduler.step_update(global_iter)
            time_e = time.time()

            global_iter += 1
            if i_iter % print_freq == 0 and local_rank == 0:
                lr = optimizer.param_groups[0]['lr']
                logger.info('[TRAIN] Epoch %d Iter %5d/%d: Loss: %.3f (%.3f), grad_norm: %.3f, lr: %.7f, time: %.3f (%.3f)'%(
                    epoch, i_iter, len(train_dataset_loader), 
                    loss.item(), np.mean(loss_list), grad_norm, lr,
                    time_e - time_s, data_time_e - data_time_s))
                detailed_loss = []
                for loss_name, loss_value in loss_dict.items():
                    detailed_loss.append(f'{loss_name}: {loss_value:.5f}')
                detailed_loss = ', '.join(detailed_loss)
                logger.info(detailed_loss)
                
                # Log cache statistics if deformable caching is enabled
                if args.cache_deformable_sampling:
                    from utils.deformable_cache import get_cache_statistics
                    cache_stats = get_cache_statistics(raw_model)
                    if cache_stats:
                        cache_info = []
                        for module_name, stats in cache_stats.items():
                            cache_info.append(f'{module_name}: hit_rate={stats["hit_rate"]:.3f}, size={stats["cache_size"]}')
                        logger.info('Cache stats: ' + ', '.join(cache_info))
                
                loss_list = []
            data_time_s = time.time()
            time_s = time.time()

            if args.iter_resume:
                if (i_iter + 1) % 50 == 0 and local_rank == 0:
                    dict_to_save = {
                        'state_dict': raw_model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'epoch': epoch,
                        'global_iter': global_iter,
                        'last_iter': i_iter + 1,
                    }
                    save_file_name = os.path.join(os.path.abspath(args.work_dir), 'iter.pth')
                    torch.save(dict_to_save, save_file_name)
                    dst_file = osp.join(args.work_dir, 'latest.pth')
                    symlink(save_file_name, dst_file)
                    logger.info(f'iter ckpt {i_iter + 1} saved!')
        
        # save checkpoint
        if local_rank == 0:
            dict_to_save = {
                'state_dict': raw_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'epoch': epoch + 1,
                'global_iter': global_iter,
            }
            save_file_name = os.path.join(os.path.abspath(args.work_dir), f'epoch_{epoch+1}.pth')
            torch.save(dict_to_save, save_file_name)
            dst_file = osp.join(args.work_dir, 'latest.pth')
            symlink(save_file_name, dst_file)

        epoch += 1
        first_run = False
        
        # eval
        if epoch % cfg.get('eval_every_epochs', 1) != 0:
            continue
        my_model.eval()
        os.environ['eval'] = 'true'
        val_loss_list = []

        with torch.no_grad():
            for i_iter_val, (input_imgs, curr_imgs, prev_imgs, next_imgs, color_imgs, \
                             img_metas, curr_aug, prev_aug, next_aug) in enumerate(val_dataset_loader):
                
                input_imgs = input_imgs.cuda()
                curr_imgs = curr_imgs.cuda()
                prev_imgs = prev_imgs.cuda()
                next_imgs = next_imgs.cuda()
                color_imgs = color_imgs.cuda()
                
                with torch.cuda.amp.autocast(amp):

                    if args.dataset == 'nuscenes' and cfg.get('sem', False):
                        sem_map = forward_openseed_model(openseed_model, curr_imgs[0] * 256., cfg.img_size)
                        img_metas[0].update({'sem': sem_map})

                    curr_feats, prev_feats, next_feats = curr_imgs, prev_imgs, next_imgs

                    result_dict = my_model(imgs=input_imgs, metas=img_metas)

                    loss_input = {
                        'curr_imgs': curr_imgs,
                        'prev_imgs': prev_imgs,
                        'next_imgs': next_imgs,
                        'curr_feats': curr_feats,
                        'prev_feats': prev_feats,
                        'next_feats': next_feats,
                        'metas': img_metas,
                        'color_imgs': color_imgs,
                    }
                    for loss_input_key, loss_input_val in cfg.loss_input_convertion.items():
                        loss_input.update({
                            loss_input_key: result_dict[loss_input_val]
                        })
                    loss, loss_dict = loss_func(loss_input)

                if args.depth_metric:
                    ms_depths = result_dict['ms_depths'][0]
                    ms_depths = ms_depths.unflatten(-1, cfg.num_rays)

                    depth_loc = ms_depths.new_tensor(img_metas[0]['depth_loc'])
                    depth_gt = ms_depths.new_tensor(img_metas[0]['depth_gt'])
                    depth_mask = torch.from_numpy(img_metas[0]['depth_mask']).cuda()
                    # depth_pred = ms_depths[0, :(ms_depths.shape[1] // 2)]
                    depth_pred = ms_depths[0]
                    depth_metric._after_step(depth_loc, depth_gt, depth_mask, depth_pred)
                
                val_loss_list.append(loss.detach().cpu().numpy())
                if i_iter_val % print_freq == 0 and local_rank == 0:
                    logger.info('[EVAL] Epoch %d Iter %5d: Loss: %.3f (%.3f)'%(
                        epoch, i_iter_val, loss.item(), np.mean(val_loss_list)))
                    detailed_loss = []
                    for loss_name, loss_value in loss_dict.items():
                        detailed_loss.append(f'{loss_name}: {loss_value:.5f}')
                    detailed_loss = ', '.join(detailed_loss)
                    logger.info(detailed_loss)
        if args.depth_metric:
            depth_metric._after_epoch()
            depth_metric._reset()
        logger.info('Current val loss is %.3f' %
                (np.mean(val_loss_list)))
    
    if writer is not None:
        writer.close()
        

if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--py-config', default='config/tpv_lidarseg.py')
    parser.add_argument('--work-dir', type=str, default='./out/tpv_lidarseg')
    parser.add_argument('--resume-from', type=str, default='')
    parser.add_argument('--hfai', action='store_true', default=False)
    parser.add_argument('--iter-resume', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gradient-accumulation', type=int, default=1)
    parser.add_argument('--depth-metric', action='store_true', default=False)
    parser.add_argument('--dataset', type=str, default='nuscenes')
    
    # Motion/static masking
    parser.add_argument('--use-motion-mask', action='store_true', default=False,
                      help='Enable motion/static masking')
    parser.add_argument('--mask-source', type=str, default='flow', choices=['flow', 'sem'],
                      help='Source for motion mask: flow or semantic')
    parser.add_argument('--lambda-flow', type=float, default=0.1,
                      help='Weight for flow consistency loss')
    parser.add_argument('--temporal-gap-schedule', type=str, default='',
                      help='Temporal gap schedule like "1,1,2,2,3"')
    
    # Two-stage MVS
    parser.add_argument('--two-stage-mvs', action='store_true', default=False,
                      help='Enable two-stage MVS with coarse/fine sampling')
    parser.add_argument('--coarse-samples', type=int, default=64,
                      help='Number of coarse samples for two-stage MVS')
    parser.add_argument('--fine-samples', type=int, default=64,
                      help='Number of fine samples for two-stage MVS')
    
    # Occupancy regularizations
    parser.add_argument('--sparsity-by-distance', action='store_true', default=True,
                      help='Enable distance-weighted sparsity')
    parser.add_argument('--sparsity-alpha', type=float, default=0.5,
                      help='Alpha parameter for distance-weighted sparsity')
    parser.add_argument('--narrowband-eikonal', action='store_true', default=True,
                      help='Enable narrowband eikonal loss')
    parser.add_argument('--eikonal-band', type=float, default=0.05,
                      help='Band width for narrowband eikonal loss')
    
    # Optional features
    parser.add_argument('--cache-deformable-sampling', action='store_true', default=False,
                      help='Cache deformable sampling offsets')
    parser.add_argument('--sem-consistency', action='store_true', default=False,
                      help='Enable semantic consistency filtering')
    parser.add_argument('--occ-flow-head', action='store_true', default=False,
                      help='Enable occupancy flow head')
    
    # Training optimizations
    parser.add_argument('--amp', action='store_true', default=True,
                      help='Enable automatic mixed precision')
    parser.add_argument('--grad-checkpoint', action='store_true', default=True,
                      help='Enable gradient checkpointing')
    
    args = parser.parse_args()
    
    ngpus = torch.cuda.device_count()
    args.gpus = ngpus
    print(args)

    if args.hfai:
        os.environ['HFAI'] = 'true'

    if ngpus > 1:
        torch.multiprocessing.spawn(main, args=(args,), nprocs=args.gpus)
    else:
        main(0, args)
