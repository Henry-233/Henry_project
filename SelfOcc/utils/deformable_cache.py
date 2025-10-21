"""
Deformable sampling cache utilities for SelfOcc.
Implements LRU cache for deformable cross-attention sampling offsets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any
from collections import OrderedDict
import hashlib
import numpy as np


class LRUCache:
    """
    LRU Cache implementation for deformable sampling offsets.
    """
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache = OrderedDict()
    
    def get(self, key: str) -> Optional[torch.Tensor]:
        """Get value from cache."""
        if key in self.cache:
            # Move to end (most recently used)
            value = self.cache.pop(key)
            self.cache[key] = value
            return value
        return None
    
    def put(self, key: str, value: torch.Tensor):
        """Put value in cache."""
        if key in self.cache:
            # Update existing key
            self.cache.pop(key)
        elif len(self.cache) >= self.max_size:
            # Remove least recently used
            self.cache.popitem(last=False)
        
        self.cache[key] = value
    
    def clear(self):
        """Clear cache."""
        self.cache.clear()
    
    def size(self) -> int:
        """Get cache size."""
        return len(self.cache)


class DeformableSamplingCache:
    """
    Cache for deformable sampling offsets in cross-attention modules.
    """
    
    def __init__(self, max_size: int = 1000, cache_threshold: float = 0.1):
        self.cache = LRUCache(max_size)
        self.cache_threshold = cache_threshold
        self.hit_count = 0
        self.miss_count = 0
    
    def _generate_key(self, pose: torch.Tensor, cam_id: int, 
                     resolution: Tuple[int, int]) -> str:
        """
        Generate cache key from pose, camera ID, and resolution.
        
        Args:
            pose: Camera pose tensor [4, 4] or [6] (translation + rotation)
            cam_id: Camera ID
            resolution: Image resolution (H, W)
            
        Returns:
            Cache key string
        """
        # Round pose values to reduce cache misses due to small differences
        if pose.dim() == 2 and pose.shape == (4, 4):
            # Extract translation and rotation
            translation = pose[:3, 3]
            rotation = pose[:3, :3].flatten()
            pose_data = torch.cat([translation, rotation])
        else:
            pose_data = pose.flatten()
        
        # Round to reduce precision
        pose_rounded = torch.round(pose_data / self.cache_threshold) * self.cache_threshold
        
        # Create hash key
        key_data = torch.cat([
            pose_rounded,
            torch.tensor([cam_id, resolution[0], resolution[1]], device=pose.device)
        ])
        
        key_str = hashlib.md5(key_data.cpu().numpy().tobytes()).hexdigest()
        return key_str
    
    def get_sampling_offsets(self, pose: torch.Tensor, cam_id: int,
                           resolution: Tuple[int, int]) -> Optional[torch.Tensor]:
        """
        Get cached sampling offsets.
        
        Args:
            pose: Camera pose
            cam_id: Camera ID
            resolution: Image resolution
            
        Returns:
            Cached sampling offsets or None
        """
        key = self._generate_key(pose, cam_id, resolution)
        offsets = self.cache.get(key)
        
        if offsets is not None:
            self.hit_count += 1
        else:
            self.miss_count += 1
        
        return offsets
    
    def put_sampling_offsets(self, pose: torch.Tensor, cam_id: int,
                           resolution: Tuple[int, int], offsets: torch.Tensor):
        """
        Cache sampling offsets.
        
        Args:
            pose: Camera pose
            cam_id: Camera ID
            resolution: Image resolution
            offsets: Sampling offsets to cache
        """
        key = self._generate_key(pose, cam_id, resolution)
        self.cache.put(key, offsets.detach().clone())
    
    def get_cache_stats(self) -> Dict[str, float]:
        """Get cache statistics."""
        total_requests = self.hit_count + self.miss_count
        hit_rate = self.hit_count / total_requests if total_requests > 0 else 0.0
        
        return {
            'hit_count': self.hit_count,
            'miss_count': self.miss_count,
            'hit_rate': hit_rate,
            'cache_size': self.cache.size()
        }
    
    def clear_cache(self):
        """Clear cache and reset statistics."""
        self.cache.clear()
        self.hit_count = 0
        self.miss_count = 0


class CachedDeformableAttention(nn.Module):
    """
    Deformable attention module with sampling offset caching.
    """
    
    def __init__(self, embed_dims: int, num_heads: int, num_points: int = 4,
                 dropout: float = 0.1, cache_enabled: bool = True,
                 cache_max_size: int = 1000):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_points = num_points
        self.cache_enabled = cache_enabled
        
        if cache_enabled:
            self.sampling_cache = DeformableSamplingCache(cache_max_size)
        else:
            self.sampling_cache = None
        
        # Deformable attention components
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_points * 2)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize attention weights."""
        nn.init.constant_(self.attention_weights.weight, 0.)
        nn.init.constant_(self.attention_weights.bias, 0.)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                reference_points: torch.Tensor, spatial_shapes: torch.Tensor,
                level_start_index: torch.Tensor, pose: Optional[torch.Tensor] = None,
                cam_id: Optional[int] = None) -> torch.Tensor:
        """
        Forward pass with optional caching.
        
        Args:
            query: Query tensor [B, N, C]
            key: Key tensor [B, N, C]
            value: Value tensor [B, N, C]
            reference_points: Reference points [B, N, 2]
            spatial_shapes: Spatial shapes [L, 2]
            level_start_index: Level start indices [L]
            pose: Camera pose for caching
            cam_id: Camera ID for caching
            
        Returns:
            Output tensor [B, N, C]
        """
        B, N, C = query.shape
        
        # Generate sampling offsets
        sampling_offsets = None
        if self.cache_enabled and pose is not None and cam_id is not None:
            resolution = (spatial_shapes[0, 0].item(), spatial_shapes[0, 1].item())
            sampling_offsets = self.sampling_cache.get_sampling_offsets(
                pose, cam_id, resolution
            )
        
        if sampling_offsets is None:
            # Compute sampling offsets
            sampling_offsets = self.attention_weights(query)
            sampling_offsets = sampling_offsets.view(B, N, self.num_heads, 
                                                   self.num_points, 2)
            
            # Cache the offsets if caching is enabled
            if self.cache_enabled and pose is not None and cam_id is not None:
                resolution = (spatial_shapes[0, 0].item(), spatial_shapes[0, 1].item())
                self.sampling_cache.put_sampling_offsets(
                    pose, cam_id, resolution, sampling_offsets
                )
        
        # Apply sampling offsets to reference points
        reference_points = reference_points.unsqueeze(2).expand(
            -1, -1, self.num_heads, -1, -1
        )
        sampling_points = reference_points + sampling_offsets
        
        # Sample values using deformable attention
        output = self._deformable_attention_forward(
            value, spatial_shapes, level_start_index, sampling_points
        )
        
        # Apply output projection
        output = self.output_proj(output)
        output = self.dropout(output)
        
        return output
    
    def _deformable_attention_forward(self, value: torch.Tensor,
                                    spatial_shapes: torch.Tensor,
                                    level_start_index: torch.Tensor,
                                    sampling_points: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for deformable attention sampling.
        """
        B, N, C = value.shape
        num_levels = spatial_shapes.shape[0]
        
        # Reshape value
        value = value.view(B, N, self.num_heads, C // self.num_heads)
        
        # Sample values at sampling points
        sampled_values = []
        for level in range(num_levels):
            level_start = level_start_index[level]
            level_end = level_start_index[level + 1] if level + 1 < num_levels else N
            
            level_value = value[:, level_start:level_end]
            level_points = sampling_points[:, level_start:level_end]
            level_shape = spatial_shapes[level]
            
            # Sample values (simplified implementation)
            sampled_level = self._sample_values(level_value, level_points, level_shape)
            sampled_values.append(sampled_level)
        
        # Concatenate sampled values
        output = torch.cat(sampled_values, dim=1)
        output = output.view(B, N, C)
        
        return output
    
    def _sample_values(self, value: torch.Tensor, points: torch.Tensor,
                      shape: torch.Tensor) -> torch.Tensor:
        """
        Sample values at given points using bilinear interpolation.
        """
        B, N, H, C = value.shape
        H_shape, W_shape = shape[0].item(), shape[1].item()
        
        # Normalize points to [-1, 1]
        points_norm = points.clone()
        points_norm[:, :, :, :, 0] = 2.0 * points_norm[:, :, :, :, 0] / W_shape - 1.0
        points_norm[:, :, :, :, 1] = 2.0 * points_norm[:, :, :, :, 1] / H_shape - 1.0
        
        # Reshape for grid_sample
        points_norm = points_norm.view(B, N, H, -1, 2)
        
        # Sample values
        sampled = F.grid_sample(
            value.permute(0, 3, 1, 2),  # [B, C, N, H]
            points_norm.view(B, N * H, -1, 2),
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        )
        
        return sampled.view(B, N, H, C)


class CachedDeformableCrossAttention(nn.Module):
    """
    Cross-attention module with deformable sampling and caching.
    """
    
    def __init__(self, embed_dims: int, num_heads: int, num_points: int = 4,
                 dropout: float = 0.1, cache_enabled: bool = True):
        super().__init__()
        self.cache_enabled = cache_enabled
        
        self.deformable_attn = CachedDeformableAttention(
            embed_dims, num_heads, num_points, dropout, cache_enabled
        )
        
        self.norm = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                reference_points: torch.Tensor, spatial_shapes: torch.Tensor,
                level_start_index: torch.Tensor, pose: Optional[torch.Tensor] = None,
                cam_id: Optional[int] = None) -> torch.Tensor:
        """
        Forward pass with residual connection.
        """
        residual = query
        
        # Apply deformable attention
        output = self.deformable_attn(
            query, key, value, reference_points, spatial_shapes,
            level_start_index, pose, cam_id
        )
        
        # Add residual connection
        output = residual + self.dropout(output)
        output = self.norm(output)
        
        return output


def apply_deformable_caching(model: nn.Module, cache_enabled: bool = True,
                           cache_max_size: int = 1000) -> None:
    """
    Apply deformable sampling caching to model.
    
    Args:
        model: PyTorch model
        cache_enabled: Whether to enable caching
        cache_max_size: Maximum cache size
    """
    def replace_deformable_attention(module_name: str, module: nn.Module):
        """Replace deformable attention modules with cached versions."""
        if hasattr(module, 'deformable_attn'):
            # Replace with cached version
            cached_module = CachedDeformableCrossAttention(
                embed_dims=module.deformable_attn.embed_dims,
                num_heads=module.deformable_attn.num_heads,
                num_points=getattr(module.deformable_attn, 'num_points', 4),
                dropout=getattr(module.deformable_attn, 'dropout', 0.1),
                cache_enabled=cache_enabled
            )
            module.deformable_attn = cached_module.deformable_attn
            print(f"Applied deformable caching to {module_name}")
    
    # Apply to all modules
    for name, module in model.named_modules():
        if 'deformable' in name.lower() or 'cross_attn' in name.lower():
            replace_deformable_attention(name, module)


def get_cache_statistics(model: nn.Module) -> Dict[str, Any]:
    """
    Get cache statistics from all cached modules.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary of cache statistics
    """
    stats = {}
    
    for name, module in model.named_modules():
        if hasattr(module, 'sampling_cache') and module.sampling_cache is not None:
            stats[name] = module.sampling_cache.get_cache_stats()
    
    return stats


def clear_all_caches(model: nn.Module) -> None:
    """
    Clear all caches in the model.
    
    Args:
        model: PyTorch model
    """
    for name, module in model.named_modules():
        if hasattr(module, 'sampling_cache') and module.sampling_cache is not None:
            module.sampling_cache.clear_cache()
            print(f"Cleared cache for {name}")
