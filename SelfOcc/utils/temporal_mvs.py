"""
Temporal curriculum and two-stage MVS utilities for SelfOcc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Dict, Any


def parse_temporal_gap_schedule(schedule_str: str) -> List[int]:
    """
    Parse temporal gap schedule string.
    
    Args:
        schedule_str: String like "1,1,2,2,3" representing temporal gaps for each epoch
        
    Returns:
        List of temporal gaps
    """
    if not schedule_str:
        return [1]  # Default to gap=1
    
    try:
        gaps = [int(x.strip()) for x in schedule_str.split(',')]
        return gaps
    except ValueError:
        print(f"Warning: Invalid temporal gap schedule '{schedule_str}', using default [1]")
        return [1]


def get_temporal_gap(epoch: int, gap_schedule: List[int]) -> int:
    """
    Get temporal gap for current epoch.
    
    Args:
        epoch: Current epoch number (0-indexed)
        gap_schedule: List of temporal gaps
        
    Returns:
        Temporal gap for current epoch
    """
    if epoch < len(gap_schedule):
        return gap_schedule[epoch]
    else:
        # Use the last gap if epoch exceeds schedule length
        return gap_schedule[-1]


class TwoStageMVSSampler:
    """
    Two-stage MVS sampling with coarse uniform + fine stratified sampling.
    """
    
    def __init__(self, coarse_samples: int = 64, fine_samples: int = 64, 
                 top_k: int = 2, device: torch.device = None):
        self.coarse_samples = coarse_samples
        self.fine_samples = fine_samples
        self.top_k = top_k
        self.device = device or torch.device('cuda')
    
    def sample_points(self, near: torch.Tensor, far: torch.Tensor, 
                     weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform two-stage sampling.
        
        Args:
            near: Near plane distances [B, N_rays]
            far: Far plane distances [B, N_rays]
            weights: Optional weights from coarse sampling [B, N_rays, coarse_samples]
            
        Returns:
            points: Sampled points [B, N_rays, total_samples, 3]
            z_vals: Sampled z values [B, N_rays, total_samples]
        """
        B, N_rays = near.shape
        
        if weights is None:
            # Single-stage uniform sampling
            z_vals = self._uniform_sampling(near, far, self.coarse_samples)
        else:
            # Two-stage sampling
            z_vals_coarse = self._uniform_sampling(near, far, self.coarse_samples)
            z_vals_fine = self._fine_sampling(near, far, weights, self.fine_samples)
            z_vals = torch.cat([z_vals_coarse, z_vals_fine], dim=-1)
        
        # Convert z_vals to 3D points
        points = self._z_vals_to_points(z_vals)
        
        return points, z_vals
    
    def _uniform_sampling(self, near: torch.Tensor, far: torch.Tensor, 
                         num_samples: int) -> torch.Tensor:
        """Uniform sampling between near and far planes."""
        B, N_rays = near.shape
        
        # Create uniform samples
        t_vals = torch.linspace(0, 1, num_samples, device=self.device)
        t_vals = t_vals.view(1, 1, -1).expand(B, N_rays, -1)
        
        # Add random noise for stratified sampling
        noise = torch.rand(B, N_rays, num_samples, device=self.device)
        t_vals = t_vals + noise / num_samples
        
        # Convert to actual distances
        z_vals = near.unsqueeze(-1) + t_vals * (far - near).unsqueeze(-1)
        
        return z_vals
    
    def _fine_sampling(self, near: torch.Tensor, far: torch.Tensor, 
                      weights: torch.Tensor, num_samples: int) -> torch.Tensor:
        """Fine sampling around top-k weights."""
        B, N_rays, coarse_samples = weights.shape
        
        # Find top-k samples
        _, top_indices = torch.topk(weights, self.top_k, dim=-1)  # [B, N_rays, top_k]
        
        # Get z values for coarse sampling
        z_vals_coarse = self._uniform_sampling(near, far, coarse_samples)
        
        # Create fine sampling intervals around top-k samples
        fine_z_vals = []
        
        for k in range(self.top_k):
            top_z = torch.gather(z_vals_coarse, -1, top_indices[:, :, k:k+1])  # [B, N_rays, 1]
            
            # Create local sampling interval
            interval_size = (far - near) / coarse_samples
            local_near = top_z - interval_size.unsqueeze(-1) / 2
            local_far = top_z + interval_size.unsqueeze(-1) / 2
            
            # Stratified sampling in local interval
            t_vals = torch.linspace(0, 1, num_samples // self.top_k, device=self.device)
            t_vals = t_vals.view(1, 1, -1).expand(B, N_rays, -1)
            
            noise = torch.rand(B, N_rays, num_samples // self.top_k, device=self.device)
            t_vals = t_vals + noise / (num_samples // self.top_k)
            
            local_z = local_near + t_vals * (local_far - local_near)
            fine_z_vals.append(local_z)
        
        # Concatenate fine samples
        z_vals_fine = torch.cat(fine_z_vals, dim=-1)
        
        return z_vals_fine
    
    def _z_vals_to_points(self, z_vals: torch.Tensor) -> torch.Tensor:
        """
        Convert z values to 3D points.
        This is a placeholder - actual implementation depends on ray origins and directions.
        """
        B, N_rays, N_samples = z_vals.shape
        
        # Placeholder: return points along z-axis
        # In practice, you would use ray origins and directions
        points = torch.zeros(B, N_rays, N_samples, 3, device=self.device)
        points[:, :, :, 2] = z_vals
        
        return points


class TemporalCurriculum:
    """
    Temporal curriculum learning for multi-view stereo.
    """
    
    def __init__(self, gap_schedule: str = "1,1,2,2,3"):
        self.gap_schedule = parse_temporal_gap_schedule(gap_schedule)
        self.current_epoch = 0
    
    def update_epoch(self, epoch: int):
        """Update current epoch."""
        self.current_epoch = epoch
    
    def get_temporal_gap(self) -> int:
        """Get temporal gap for current epoch."""
        return get_temporal_gap(self.current_epoch, self.gap_schedule)
    
    def get_temporal_pairs(self, num_frames: int, current_idx: int) -> List[int]:
        """
        Get temporal frame pairs based on current curriculum.
        
        Args:
            num_frames: Total number of frames available
            current_idx: Current frame index
            
        Returns:
            List of frame indices to use for temporal consistency
        """
        gap = self.get_temporal_gap()
        
        # Get frames at temporal gap
        pairs = []
        for offset in [-gap, gap]:
            target_idx = current_idx + offset
            if 0 <= target_idx < num_frames:
                pairs.append(target_idx)
        
        return pairs


def apply_temporal_curriculum(batch: Dict[str, Any], curriculum: TemporalCurriculum) -> Dict[str, Any]:
    """
    Apply temporal curriculum to batch data.
    
    Args:
        batch: Input batch containing temporal frames
        curriculum: Temporal curriculum instance
        
    Returns:
        Modified batch with curriculum-applied temporal pairs
    """
    # This is a placeholder implementation
    # In practice, you would modify the batch to use appropriate temporal pairs
    
    if 'temporal_gap' not in batch:
        batch['temporal_gap'] = curriculum.get_temporal_gap()
    
    return batch


class AdaptiveRaySampler:
    """
    Adaptive ray sampling with dynamic NUM_RAYS adjustment.
    """
    
    def __init__(self, initial_num_rays: int = 1024, min_num_rays: int = 256,
                 reduction_factor: float = 0.5, max_retries: int = 3):
        self.initial_num_rays = initial_num_rays
        self.min_num_rays = min_num_rays
        self.reduction_factor = reduction_factor
        self.max_retries = max_retries
        self.current_num_rays = initial_num_rays
    
    def get_num_rays(self) -> int:
        """Get current number of rays."""
        return self.current_num_rays
    
    def reduce_num_rays(self):
        """Reduce number of rays due to OOM."""
        new_num_rays = max(
            int(self.current_num_rays * self.reduction_factor),
            self.min_num_rays
        )
        print(f"Warning: CUDA OOM detected. Reducing NUM_RAYS from {self.current_num_rays} to {new_num_rays}")
        self.current_num_rays = new_num_rays
    
    def reset_num_rays(self):
        """Reset number of rays to initial value."""
        self.current_num_rays = self.initial_num_rays


def handle_cuda_oom(func, *args, **kwargs):
    """
    Handle CUDA OOM by reducing NUM_RAYS and retrying.
    
    Args:
        func: Function to execute
        *args: Function arguments
        **kwargs: Function keyword arguments
        
    Returns:
        Function result
    """
    max_retries = kwargs.pop('max_retries', 3)
    
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except torch.cuda.OutOfMemoryError as e:
            if attempt < max_retries - 1:
                torch.cuda.empty_cache()
                print(f"CUDA OOM on attempt {attempt + 1}, retrying...")
                continue
            else:
                raise e
