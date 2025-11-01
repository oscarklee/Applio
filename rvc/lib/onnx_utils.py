"""
ONNX Runtime with TensorRT optimization for Jetson Orin Nano.
Provides ContentVec model with hardware-accelerated inference.
"""

import os
import numpy as np
import onnxruntime as ort
import torch
from typing import Optional


class ONNXModelLoader:
    """Manages ONNX Runtime sessions with TensorRT optimization."""
    
    def __init__(self, cache_dir: str = None):
        self.cache_dir = cache_dir or os.path.expanduser("~/dev/applio/.cache/trt")
        os.makedirs(self.cache_dir, exist_ok=True)
        os.environ['ORT_TENSORRT_ENGINE_CACHE_ENABLE'] = '1'
        os.environ['ORT_TENSORRT_CACHE_PATH'] = self.cache_dir
        self.sessions = {}
        
    def get_providers(self) -> list:
        """Get execution providers in priority order: TensorRT → CUDA → CPU."""
        providers = []
        
        if 'TensorrtExecutionProvider' in ort.get_available_providers():
            providers.append(('TensorrtExecutionProvider', {
                'trt_fp16_enable': True,
                'trt_engine_cache_enable': True,
                'trt_engine_cache_path': self.cache_dir,
                'trt_max_workspace_size': 2 * 1024 * 1024 * 1024,
            }))
        
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.append(('CUDAExecutionProvider', {
                'cudnn_conv_algo_search': 'EXHAUSTIVE',
                'gpu_mem_limit': 4 * 1024 * 1024 * 1024,
            }))
        
        providers.append(('CPUExecutionProvider', {}))
        return providers
    
    def load_model(self, model_path: str, model_name: str = None) -> ort.InferenceSession:
        """Load ONNX model with TensorRT optimization."""
        if model_name and model_name in self.sessions:
            return self.sessions[model_name]
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        providers = self.get_providers()
        session = ort.InferenceSession(
            model_path, sess_options,
            providers=[p[0] for p in providers],
            provider_options=[p[1] for p in providers]
        )
        
        if model_name:
            self.sessions[model_name] = session
        
        provider = session.get_providers()[0]
        print(f"✅ ContentVec loaded: {os.path.basename(model_path)} ({provider})")
        
        return session


class ONNXContentVec:
    """ONNX ContentVec model - drop-in replacement for PyTorch version."""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model_path = model_path
        self.device = device
        self.loader = ONNXModelLoader()
        self.session = self.loader.load_model(model_path, "contentvec")
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        
        self._load_final_proj()
    
    def _load_final_proj(self):
        """Load final_proj layer for RVC pipeline compatibility."""
        try:
            contentvec_path = os.path.expanduser(
                "~/dev/applio/applio_repo/rvc/models/embedders/contentvec"
            )
            if os.path.exists(os.path.join(contentvec_path, "pytorch_model.bin")):
                from rvc.lib.utils import HubertModelWithFinalProj
                pt_model = HubertModelWithFinalProj.from_pretrained(contentvec_path)
                self.final_proj = pt_model.final_proj.to(self.device)
                self.final_proj.eval()
            else:
                self.final_proj = lambda x: x[..., :256]
        except Exception:
            self.final_proj = lambda x: x[..., :256]
    
    def __call__(self, x):
        """Run inference with automatic chunking for variable-length inputs."""
        is_torch = isinstance(x, torch.Tensor)
        if is_torch:
            x_np = x.detach().cpu().numpy()
            original_device = x.device
        else:
            x_np = x
            original_device = None
        
        if x_np.ndim == 1:
            x_np = x_np[np.newaxis, :]
        
        batch_size, input_length = x_np.shape
        expected_length = self.input_shape[1]
        
        if input_length == expected_length:
            outputs = self.session.run(
                [self.output_name],
                {self.input_name: x_np.astype(np.float32)}
            )
            result = outputs[0]
        else:
            # Process in non-overlapping chunks
            chunk_size = expected_length
            num_chunks = (input_length + chunk_size - 1) // chunk_size
            results = []
            
            for i in range(num_chunks):
                start = i * chunk_size
                end = min(start + chunk_size, input_length)
                chunk = x_np[:, start:end]
                
                if chunk.shape[1] < chunk_size:
                    pad_width = chunk_size - chunk.shape[1]
                    chunk = np.pad(chunk, ((0, 0), (0, pad_width)), mode='constant')
                
                chunk_output = self.session.run(
                    [self.output_name],
                    {self.input_name: chunk.astype(np.float32)}
                )[0]
                
                # Trim padding from last chunk
                if i == num_chunks - 1 and end < start + chunk_size:
                    actual_samples = end - start
                    expected_time_steps = int(actual_samples / 320)
                    chunk_output = chunk_output[:, :expected_time_steps, :]
                
                results.append(chunk_output)
            
            result = np.concatenate(results, axis=1)
        
        # Convert back to torch and return
        if is_torch and original_device is not None:
            result = torch.from_numpy(result).to(original_device)
        elif is_torch:
            result = torch.from_numpy(result)
        
        if is_torch:
            return {"last_hidden_state": result}
        else:
            return result
    
    def to(self, device):
        self.device = device
        return self
    
    def eval(self):
        return self
    
    def float(self):
        return self
    
    def half(self):
        return self
    
    def cpu(self):
        self.device = 'cpu'
        return self
    
    def cuda(self):
        self.device = 'cuda'
        return self


def load_contentvec_onnx(model_path: str = None, device: str = "cuda") -> ONNXContentVec:
    """Load ContentVec ONNX model with TensorRT optimization."""
    if model_path is None:
        project_root = os.path.expanduser("~/dev/applio")
        model_path = os.path.join(project_root, "models", "contentvec_jetson-trt-32k-b512.onnx")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ContentVec ONNX model not found: {model_path}")
    
    return ONNXContentVec(model_path, device)
