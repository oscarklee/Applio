"""
Memory management utilities for Jetson Orin Nano.
Automatic GPU memory cleanup to prevent OOM errors.
"""

import torch
import gc
import os


class JetsonMemoryManager:
    """Manages GPU memory on Jetson devices."""
    
    @staticmethod
    def clear_gpu_cache():
        """Clear GPU memory cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            gc.collect()
    
    @staticmethod
    def get_memory_stats():
        """Get current GPU memory statistics."""
        if not torch.cuda.is_available():
            return None
        
        allocated = torch.cuda.memory_allocated() / (1024**2)
        reserved = torch.cuda.memory_reserved() / (1024**2)
        max_allocated = torch.cuda.max_memory_allocated() / (1024**2)
        
        return {
            'allocated_mb': allocated,
            'reserved_mb': reserved,
            'max_allocated_mb': max_allocated,
        }
    
    @staticmethod
    def print_memory_stats(prefix=""):
        """Print GPU memory statistics."""
        stats = JetsonMemoryManager.get_memory_stats()
        if stats:
            print(f"{prefix}GPU Memory: {stats['allocated_mb']:.1f}MB allocated, "
                  f"{stats['reserved_mb']:.1f}MB reserved")
    
    @staticmethod
    def aggressive_cleanup():
        """Aggressive memory cleanup for Jetson."""
        if torch.cuda.is_available():
            # Synchronize all CUDA operations first
            torch.cuda.synchronize()
            
            # Clear cache multiple times
            for _ in range(5):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                gc.collect()
            
            # Reset memory stats
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()
            
            # Force Python garbage collection (multiple passes)
            for _ in range(3):
                gc.collect()


# Global memory manager instance
memory_manager = JetsonMemoryManager()


def cleanup_after_inference():
    """Cleanup hook to be called after inference."""
    memory_manager.aggressive_cleanup()

