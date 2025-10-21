"""
Semantic consistency filtering utilities for SelfOcc.
Filters semantic labels based on temporal and multi-camera consistency.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import cv2


class SemanticConsistencyFilter:
    """
    Semantic consistency filter for multi-camera temporal sequences.
    """
    
    def __init__(self, consistency_threshold: float = 0.6, 
                 temporal_window: int = 3, min_votes: int = 2):
        self.consistency_threshold = consistency_threshold
        self.temporal_window = temporal_window
        self.min_votes = min_votes
        self.semantic_history = defaultdict(list)
    
    def filter_semantic_labels(self, semantic_maps: Dict[str, torch.Tensor],
                             camera_ids: List[str], timestamps: List[int]) -> Dict[str, torch.Tensor]:
        """
        Filter semantic labels based on temporal and multi-camera consistency.
        
        Args:
            semantic_maps: Dictionary of semantic maps {camera_id: semantic_map}
            camera_ids: List of camera IDs
            timestamps: List of timestamps
            
        Returns:
            Filtered semantic maps
        """
        filtered_maps = {}
        
        for i, cam_id in enumerate(camera_ids):
            semantic_map = semantic_maps[cam_id]
            timestamp = timestamps[i]
            
            # Get consistent semantic labels
            consistent_map = self._get_consistent_labels(
                semantic_map, cam_id, timestamp, semantic_maps, camera_ids, timestamps
            )
            
            filtered_maps[cam_id] = consistent_map
        
        return filtered_maps
    
    def _get_consistent_labels(self, current_map: torch.Tensor, cam_id: str,
                             timestamp: int, all_maps: Dict[str, torch.Tensor],
                             camera_ids: List[str], timestamps: List[int]) -> torch.Tensor:
        """
        Get consistent semantic labels for a single camera.
        """
        B, H, W = current_map.shape
        consistent_map = current_map.clone()
        
        # Get temporal neighbors
        temporal_neighbors = self._get_temporal_neighbors(
            timestamp, timestamps, self.temporal_window
        )
        
        # Get spatial neighbors (other cameras at same timestamp)
        spatial_neighbors = self._get_spatial_neighbors(
            cam_id, camera_ids, timestamp, timestamps
        )
        
        # For each pixel, check consistency across neighbors
        for b in range(B):
            for h in range(H):
                for w in range(W):
                    current_label = current_map[b, h, w].item()
                    
                    # Skip background/unknown labels
                    if current_label <= 0:
                        continue
                    
                    # Collect votes from neighbors
                    votes = self._collect_votes(
                        current_label, b, h, w, temporal_neighbors, spatial_neighbors,
                        all_maps, camera_ids, timestamps
                    )
                    
                    # Apply consistency filtering
                    if votes < self.min_votes:
                        consistent_map[b, h, w] = 0  # Mark as inconsistent
        
        return consistent_map
    
    def _get_temporal_neighbors(self, timestamp: int, timestamps: List[int],
                              window: int) -> List[int]:
        """Get temporal neighbor indices."""
        neighbors = []
        current_idx = timestamps.index(timestamp)
        
        for i in range(max(0, current_idx - window), 
                      min(len(timestamps), current_idx + window + 1)):
            if i != current_idx:
                neighbors.append(i)
        
        return neighbors
    
    def _get_spatial_neighbors(self, cam_id: str, camera_ids: List[str],
                             timestamp: int, timestamps: List[int]) -> List[int]:
        """Get spatial neighbor indices (other cameras at same timestamp)."""
        neighbors = []
        current_idx = camera_ids.index(cam_id)
        
        for i, (other_cam_id, other_timestamp) in enumerate(zip(camera_ids, timestamps)):
            if i != current_idx and other_timestamp == timestamp:
                neighbors.append(i)
        
        return neighbors
    
    def _collect_votes(self, label: int, b: int, h: int, w: int,
                      temporal_neighbors: List[int], spatial_neighbors: List[int],
                      all_maps: Dict[str, torch.Tensor], camera_ids: List[str],
                      timestamps: List[int]) -> int:
        """Collect votes for a label from neighboring cameras/timestamps."""
        votes = 1  # Count current label as one vote
        
        # Check temporal neighbors
        for neighbor_idx in temporal_neighbors:
            neighbor_cam_id = camera_ids[neighbor_idx]
            neighbor_map = all_maps[neighbor_cam_id]
            
            if neighbor_map[b, h, w].item() == label:
                votes += 1
        
        # Check spatial neighbors
        for neighbor_idx in spatial_neighbors:
            neighbor_cam_id = camera_ids[neighbor_idx]
            neighbor_map = all_maps[neighbor_cam_id]
            
            if neighbor_map[b, h, w].item() == label:
                votes += 1
        
        return votes


class TemporalSemanticSmoothing:
    """
    Temporal smoothing for semantic labels to reduce noise.
    """
    
    def __init__(self, smoothing_factor: float = 0.7, history_length: int = 5):
        self.smoothing_factor = smoothing_factor
        self.history_length = history_length
        self.semantic_history = defaultdict(list)
    
    def smooth_semantic_labels(self, semantic_maps: Dict[str, torch.Tensor],
                             camera_ids: List[str], timestamps: List[int]) -> Dict[str, torch.Tensor]:
        """
        Apply temporal smoothing to semantic labels.
        """
        smoothed_maps = {}
        
        for i, cam_id in enumerate(camera_ids):
            semantic_map = semantic_maps[cam_id]
            timestamp = timestamps[i]
            
            # Get smoothed labels
            smoothed_map = self._apply_temporal_smoothing(
                semantic_map, cam_id, timestamp
            )
            
            smoothed_maps[cam_id] = smoothed_map
        
        return smoothed_maps
    
    def _apply_temporal_smoothing(self, current_map: torch.Tensor, 
                                cam_id: str, timestamp: int) -> torch.Tensor:
        """Apply temporal smoothing to a single semantic map."""
        # Add current map to history
        self.semantic_history[cam_id].append(current_map.clone())
        
        # Keep only recent history
        if len(self.semantic_history[cam_id]) > self.history_length:
            self.semantic_history[cam_id].pop(0)
        
        # Compute smoothed map
        if len(self.semantic_history[cam_id]) == 1:
            return current_map
        
        # Weighted average of recent maps
        smoothed_map = torch.zeros_like(current_map)
        total_weight = 0
        
        for i, hist_map in enumerate(self.semantic_history[cam_id]):
            weight = self.smoothing_factor ** (len(self.semantic_history[cam_id]) - 1 - i)
            smoothed_map += weight * hist_map.float()
            total_weight += weight
        
        smoothed_map = smoothed_map / total_weight
        
        # Convert back to integer labels
        smoothed_map = torch.round(smoothed_map).long()
        
        return smoothed_map


class MultiCameraSemanticAlignment:
    """
    Multi-camera semantic alignment for consistent labeling.
    """
    
    def __init__(self, alignment_method: str = 'majority_vote'):
        self.alignment_method = alignment_method
    
    def align_semantic_labels(self, semantic_maps: Dict[str, torch.Tensor],
                            camera_ids: List[str]) -> Dict[str, torch.Tensor]:
        """
        Align semantic labels across multiple cameras.
        """
        if self.alignment_method == 'majority_vote':
            return self._majority_vote_alignment(semantic_maps, camera_ids)
        elif self.alignment_method == 'confidence_weighted':
            return self._confidence_weighted_alignment(semantic_maps, camera_ids)
        else:
            raise ValueError(f"Unknown alignment method: {self.alignment_method}")
    
    def _majority_vote_alignment(self, semantic_maps: Dict[str, torch.Tensor],
                               camera_ids: List[str]) -> Dict[str, torch.Tensor]:
        """Align labels using majority voting."""
        aligned_maps = {}
        
        # Get common spatial dimensions
        first_map = list(semantic_maps.values())[0]
        B, H, W = first_map.shape
        
        for cam_id in camera_ids:
            aligned_map = torch.zeros_like(first_map)
            
            for b in range(B):
                for h in range(H):
                    for w in range(W):
                        # Collect votes from all cameras
                        votes = defaultdict(int)
                        for other_cam_id in camera_ids:
                            label = semantic_maps[other_cam_id][b, h, w].item()
                            votes[label] += 1
                        
                        # Select majority vote
                        majority_label = max(votes.items(), key=lambda x: x[1])[0]
                        aligned_map[b, h, w] = majority_label
            
            aligned_maps[cam_id] = aligned_map
        
        return aligned_maps
    
    def _confidence_weighted_alignment(self, semantic_maps: Dict[str, torch.Tensor],
                                     camera_ids: List[str]) -> Dict[str, torch.Tensor]:
        """Align labels using confidence-weighted voting."""
        aligned_maps = {}
        
        # Compute confidence scores (simplified)
        confidence_scores = self._compute_confidence_scores(semantic_maps, camera_ids)
        
        first_map = list(semantic_maps.values())[0]
        B, H, W = first_map.shape
        
        for cam_id in camera_ids:
            aligned_map = torch.zeros_like(first_map)
            
            for b in range(B):
                for h in range(H):
                    for w in range(W):
                        # Weighted voting
                        weighted_votes = defaultdict(float)
                        total_weight = 0
                        
                        for other_cam_id in camera_ids:
                            label = semantic_maps[other_cam_id][b, h, w].item()
                            confidence = confidence_scores[other_cam_id][b, h, w]
                            weighted_votes[label] += confidence
                            total_weight += confidence
                        
                        if total_weight > 0:
                            # Normalize weights
                            for label in weighted_votes:
                                weighted_votes[label] /= total_weight
                            
                            # Select highest weighted vote
                            best_label = max(weighted_votes.items(), key=lambda x: x[1])[0]
                            aligned_map[b, h, w] = best_label
            
            aligned_maps[cam_id] = aligned_map
        
        return aligned_maps
    
    def _compute_confidence_scores(self, semantic_maps: Dict[str, torch.Tensor],
                                 camera_ids: List[str]) -> Dict[str, torch.Tensor]:
        """Compute confidence scores for semantic labels."""
        confidence_scores = {}
        
        for cam_id in camera_ids:
            semantic_map = semantic_maps[cam_id]
            B, H, W = semantic_map.shape
            
            # Simple confidence based on label consistency in local neighborhood
            confidence = torch.ones_like(semantic_map.float())
            
            for b in range(B):
                for h in range(H):
                    for w in range(W):
                        label = semantic_map[b, h, w].item()
                        
                        # Count consistent neighbors
                        consistent_neighbors = 0
                        total_neighbors = 0
                        
                        for dh in [-1, 0, 1]:
                            for dw in [-1, 0, 1]:
                                if dh == 0 and dw == 0:
                                    continue
                                
                                nh, nw = h + dh, w + dw
                                if 0 <= nh < H and 0 <= nw < W:
                                    neighbor_label = semantic_map[b, nh, nw].item()
                                    total_neighbors += 1
                                    if neighbor_label == label:
                                        consistent_neighbors += 1
                        
                        if total_neighbors > 0:
                            confidence[b, h, w] = consistent_neighbors / total_neighbors
            
            confidence_scores[cam_id] = confidence
        
        return confidence_scores


class SemanticConsistencyPipeline:
    """
    Complete pipeline for semantic consistency filtering.
    """
    
    def __init__(self, consistency_threshold: float = 0.6,
                 smoothing_factor: float = 0.7,
                 alignment_method: str = 'majority_vote'):
        self.consistency_filter = SemanticConsistencyFilter(consistency_threshold)
        self.temporal_smoothing = TemporalSemanticSmoothing(smoothing_factor)
        self.multi_camera_alignment = MultiCameraSemanticAlignment(alignment_method)
    
    def process_semantic_labels(self, semantic_maps: Dict[str, torch.Tensor],
                              camera_ids: List[str], timestamps: List[int]) -> Dict[str, torch.Tensor]:
        """
        Process semantic labels through the complete pipeline.
        """
        # Step 1: Multi-camera alignment
        aligned_maps = self.multi_camera_alignment.align_semantic_labels(
            semantic_maps, camera_ids
        )
        
        # Step 2: Temporal smoothing
        smoothed_maps = self.temporal_smoothing.smooth_semantic_labels(
            aligned_maps, camera_ids, timestamps
        )
        
        # Step 3: Consistency filtering
        filtered_maps = self.consistency_filter.filter_semantic_labels(
            smoothed_maps, camera_ids, timestamps
        )
        
        return filtered_maps
    
    def get_consistency_stats(self, semantic_maps: Dict[str, torch.Tensor],
                            camera_ids: List[str], timestamps: List[int]) -> Dict[str, float]:
        """
        Get consistency statistics for semantic labels.
        """
        stats = {}
        
        # Compute consistency metrics
        total_pixels = 0
        consistent_pixels = 0
        
        for cam_id in camera_ids:
            semantic_map = semantic_maps[cam_id]
            B, H, W = semantic_map.shape
            
            for b in range(B):
                for h in range(H):
                    for w in range(W):
                        total_pixels += 1
                        
                        # Check consistency with neighbors
                        if self._is_consistent_pixel(
                            semantic_map[b, h, w].item(), b, h, w,
                            semantic_maps, camera_ids, timestamps
                        ):
                            consistent_pixels += 1
        
        stats['consistency_rate'] = consistent_pixels / total_pixels if total_pixels > 0 else 0.0
        stats['total_pixels'] = total_pixels
        stats['consistent_pixels'] = consistent_pixels
        
        return stats
    
    def _is_consistent_pixel(self, label: int, b: int, h: int, w: int,
                           semantic_maps: Dict[str, torch.Tensor],
                           camera_ids: List[str], timestamps: List[int]) -> bool:
        """Check if a pixel is consistent with its neighbors."""
        if label <= 0:
            return True  # Background/unknown labels are always consistent
        
        # Count consistent neighbors
        consistent_neighbors = 0
        total_neighbors = 0
        
        for cam_id in camera_ids:
            semantic_map = semantic_maps[cam_id]
            B, H, W = semantic_map.shape
            
            if b < B and h < H and w < W:
                neighbor_label = semantic_map[b, h, w].item()
                total_neighbors += 1
                if neighbor_label == label:
                    consistent_neighbors += 1
        
        # Consider consistent if majority of neighbors agree
        return consistent_neighbors / total_neighbors >= 0.5 if total_neighbors > 0 else True
