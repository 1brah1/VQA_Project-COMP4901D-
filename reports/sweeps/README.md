# Sweep logs

Raw output from `scripts/benchmark_compression.py` on the Jetson Orin NX, unedited.

**Ignore the accuracy fields in both LoRA files.** The adapters were trained on augmented copies of the 28 images they are scored on here. Latency and memory are fine to use.

| File | Model | Ran as |
|---|---|---|
| `fp16_qwen0p5b_lora_c576_192_81_36_9_t4_labelonly.json` | Qwen2.5-0.5B + LoRA | FP16 |
| `fp16_qwen1p5b_lora_c576_192_81_36_9_t4_labelonly.json` | Qwen2.5-1.5B + LoRA | FP32 (FP16 was requested) |

The logs for the 0.5B sweep without LoRA were not committed. Its results are in [`RESULTS_SUMMARY.md`](../../RESULTS_SUMMARY.md).
