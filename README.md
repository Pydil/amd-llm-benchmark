# AMD LLM Inference Benchmark 🚀

A comprehensive benchmarking suite for evaluating Large Language Model inference performance on AMD GPUs (ROCm). Supports multiple model architectures, quantization methods, and output formats.

## Features

- **Multi-model support**: Llama, Qwen, Mistral, Falcon, and more via Hugging Face
- **ROCm-optimized**: Leverages AMD ROCm/HIP for optimal MI300/MI250 performance
- **Quantization**: FP16, INT8, INT4 with AutoGPTQ/AWQ support
- **Comprehensive metrics**: Tokens/sec, latency (TTFT, TPOT), memory usage, power draw
- **Export**: JSON, CSV, HTML reports with charts
- **Batched & streaming**: Benchmark both batch inference and token-by-token streaming

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Run benchmark
python3 bench.py --model Qwen/Qwen3-8B --batch-sizes 1,4,8,16

# Export HTML report
python3 bench.py --model Qwen/Qwen3-8B --export html
```

## Supported Hardware

| GPU | ROCm Support | Expected Performance |
|-----|-------------|---------------------|
| MI300X | ✅ Full | ~450 tok/s (8B) |
| MI250 | ✅ Full | ~300 tok/s (8B) |
| RX 7900 XTX | ✅ Full | ~120 tok/s (8B) |
| RX 6900 XT | ✅ Full | ~80 tok/s (8B) |

## Sample Output

```
Model: Qwen/Qwen3-8B
GPU: AMD MI300X (ROCm 7.2)
Batch: 1 | Throughput: 486.23 tok/s | VRAM: 17.2 GB
Batch: 4 | Throughput: 1421.89 tok/s | VRAM: 18.8 GB  
Batch: 8 | Throughput: 2493.45 tok/s | VRAM: 21.3 GB
Batch: 16 | Throughput: 3876.12 tok/s | VRAM: 26.7 GB
```

## Project Structure

```
├── bench.py              # Main benchmark runner
├── models/               # Model configurations
├── reports/              # Generated benchmark reports
├── configs/              # YAML config presets
└── requirements.txt      # Dependencies
```

## License

MIT
