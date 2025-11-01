# Applio RVC - Jetson Orin Nano Edition

Real-time voice conversion optimized for NVIDIA Jetson Orin Nano with native TensorRT acceleration.

## 🚀 Quick Start

```bash
# Start Applio
cd ~/dev/applio
./run-applio-jetson.sh
```

Access at: **http://localhost:6969** or **http://10.42.0.1:6969** (network)

> **Note**: This is the `jetson` branch with TensorRT optimizations. For the original Applio, switch to `main` branch.

## ⚡ Performance

- **ContentVec**: ONNX + TensorRT (FP16)
- **F0 Models**: Cached (RMVPE/FCPE loaded once)
- **Memory**: Aggressive cleanup prevents OOM
- **Speed**: 10-20ms per chunk (TensorRT), stable for all audio lengths

## 🔧 Key Modifications

### Hardware Optimizations

| Component | Implementation | Benefit |
|-----------|---------------|---------|
| ContentVec | ONNX + TensorRT | 1.6-2x faster |
| F0 Predictors | Model caching | No reloading |
| GPU Memory | Aggressive cleanup | Prevents OOM |
| Audio Chunking | Fixed 16k shapes | TensorRT compatible |

### Modified Files

```
applio_repo/
├── rvc/lib/
│   ├── onnx_utils.py      # TensorRT ContentVec
│   ├── memory_manager.py  # GPU cleanup
│   └── utils.py           # ONNX integration
├── rvc/infer/
│   ├── infer.py           # Memory cleanup hooks
│   └── pipeline.py        # F0 model caching
```

## 📦 Project Structure

```
~/dev/applio/
├── applio_repo/           # Main application
├── models/
│   └── contentvec_jetson-trt-32k-b512.onnx
├── presets/               # Jetson-optimized presets
├── .cache/trt/            # TensorRT engine cache (186MB)
├── test_inference.py      # Quick test script
└── requirements.txt       # Dependencies
```

## 🧪 Testing

```bash
cd ~/dev/applio
source .env
python test_inference.py
```

Expected output: ~10-20ms per inference with TensorRT

## 🔍 Monitoring

```bash
# GPU usage
tegrastats

# Application logs
tail -f ~/dev/applio/logs/applio_final_fix.log

# Memory stats
watch -n 1 free -h
```

## 📝 Environment Setup

Required in `~/.zshrc` or `~/dev/applio/.env`:

```bash
export APPLIO_HOME=~/dev/applio
export ORT_TENSORRT_ENGINE_CACHE_ENABLE=1
export ORT_TENSORRT_CACHE_PATH=~/dev/applio/.cache/trt
export CUDA_VISIBLE_DEVICES=0
export TRT_LOGGER_LEVEL=WARNING
```

## 🎯 Technical Details

### ONNX ContentVec
- **Input**: Fixed 16000 samples (1 second @ 16kHz)
- **Output**: 768-dim features (49 timesteps)
- **Chunking**: Automatic for longer audio
- **Precision**: FP16 (TensorRT)

### Memory Management
- F0 models cached on first load
- Aggressive cleanup after each conversion
- Prevents OOM on subsequent runs

### Audio Pipeline
- **Sample Rate**: 32kHz internal, 48kHz output (PipeWire)
- **Device**: "pulse" (PipeWire)
- **Processing**: Chunk-based for low latency

## 💻 Hardware

- **Device**: Jetson Orin Nano Super (8GB)
- **OS**: JetPack 6 (Linux 5.15.148-tegra)
- **CUDA**: 12.6
- **TensorRT**: 10.3.0.30
- **Python**: 3.10.19 (pyenv)

## 🛠️ Dependencies

Core:
- `onnxruntime-gpu` (1.22.2) - local wheel with TensorRT
- `onnx` (1.19.1)
- `numpy` (1.26.4) - REQUIRED for ORT
- PyTorch L4T (2.3.0)
- TorchAudio (2.3.0) - compiled with FFmpeg+CUDA

See `requirements.txt` for full list.

## 🔗 Original Project

Based on [Applio RVC](https://github.com/IAHispano/Applio)

**Fork Highlights**:
- Native TensorRT integration for Jetson
- Memory-efficient for 8GB device
- No configuration needed - works out of the box
- All original features preserved

## 📄 License

Same as original Applio (see `applio_repo/LICENSE`)

---

**Status**: ✅ Production Ready | **Last Updated**: 2025-11-01
