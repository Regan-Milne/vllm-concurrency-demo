#!/usr/bin/env python3
"""Test script to verify CUDA functionality with PyTorch"""

import torch
import sys

def test_cuda():
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    
    if torch.cuda.is_available():
        print("CUDA version:", torch.version.cuda)
        print("Number of CUDA devices:", torch.cuda.device_count())
        
        for i in range(torch.cuda.device_count()):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
        
        # Test basic CUDA operations
        try:
            x = torch.randn(1000, 1000).cuda()
            y = torch.randn(1000, 1000).cuda()
            z = torch.mm(x, y)
            print("✅ CUDA tensor operations working!")
            print(f"Result tensor shape: {z.shape}")
            print(f"Result tensor device: {z.device}")
        except Exception as e:
            print(f"❌ CUDA tensor operations failed: {e}")
    else:
        print("❌ CUDA not available")
        return False
    
    return True

if __name__ == "__main__":
    success = test_cuda()
    sys.exit(0 if success else 1)
