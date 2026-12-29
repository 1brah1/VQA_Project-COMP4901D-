## Jetson (Orin NX 16GB) benchmark recipe

### 1) FP16

Install dependencies (Jetson PyTorch is usually installed via NVIDIA wheels; then):

```bash
pip install -r requirements-jetson.txt
```

Run the compression sweep:

```bash
python scripts/benchmark_compression.py --out reports/fp16_benchmark.json
```

### 2) INT4 (AWQ): not on the Jetson

AutoAWQ does not work with the Jetson's Python 3.8 on aarch64, and `load_llm_awq` raises an error there. We have no INT4 measurements.

On an x86_64 machine with CUDA you can still try it:

```bash
pip install -r requirements-quant.txt
python scripts/quantize_llm_awq.py --model Qwen/Qwen2.5-0.5B-Instruct --out quantized/qwen2p5_0p5b_awq_int4
python scripts/benchmark_compression.py \
  --llm quantized/qwen2p5_0p5b_awq_int4 --llm_mode awq \
  --out reports/awq_int4_benchmark.json
```
