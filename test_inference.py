#!/usr/bin/env python3
"""
Applio + TensorRT Inference Test
Tests ONNX ContentVec with various audio lengths.
"""

import sys
import time
import torch

sys.path.insert(0, '/home/oscarklee/dev/applio/applio_repo')

print("="*60)
print("Applio + TensorRT Inference Test")
print("="*60)

# Load ONNX ContentVec
from rvc.lib.onnx_utils import load_contentvec_onnx

print("\n[1/3] Loading ONNX ContentVec...")
start = time.time()
model = load_contentvec_onnx()
print(f"✅ Loaded in {time.time() - start:.2f}s\n")

# Test cases
test_cases = [
    ("Exact (16000)", 16000),
    ("Short (8000)", 8000),
    ("Long (106880)", 106880),
]

print("[2/3] Running inference tests...")
for name, length in test_cases:
    dummy_input = torch.randn(1, length).cuda()
    start = time.time()
    output = model(dummy_input)
    elapsed = time.time() - start
    print(f"  {name:20} -> {elapsed*1000:6.1f}ms | Output: {output['last_hidden_state'].shape}")

# Memory stats
print("\n[3/3] GPU Memory Stats:")
allocated = torch.cuda.memory_allocated() / 1024**2
reserved = torch.cuda.memory_reserved() / 1024**2
print(f"  Allocated: {allocated:.1f}MB")
print(f"  Reserved: {reserved:.1f}MB")

print("\n" + "="*60)
print("✅ All tests passed!")
print("="*60)

