# Academic Report: Real-Time VQA Navigation Assistant on Jetson

Prepared for COMP4901D (Group 9)

## Abstract

This project develops and evaluates a real-time visual navigation assistant for edge deployment on NVIDIA Jetson Orin NX. The system combines a compact vision-language model pipeline with deterministic token compression and local text-to-speech feedback. We evaluate latency and prediction quality under multiple compression levels and runtime modes, and keep decoding short to limit delay.

## 1. Problem Statement

Assistive navigation requires low end-to-end delay from scene capture to user feedback. On constrained edge hardware, this requires optimizing both model throughput and output reliability. The practical target is a robust pipeline that produces understandable guidance with minimal lag while preserving enough scene detail for safety-relevant tasks.

## 2. System Overview

Pipeline stages:
1. Image encoding with SigLIP (`google/siglip-base-patch16-384`).
2. Spatial token compression from 576 tokens to a target set (`576, 192, 81, 36, 9`).
3. Prefix VLM inference with Qwen2.5-0.5B.
4. Task-specific classification extraction from generated text.
5. Speech rendering through fallback TTS backends (`piper,silero,pyttsx3`), with Piper as preferred runtime.

## 3. Methods and Experimental Design

### 3.1 Compression Study

We sweep all supported targets for a 24x24 token grid:
- 576 (no compression)
- 192
- 81
- 36
- 9

For each target, we record:
- `accuracy_gt_known`
- `unknown_rate`
- stage timing summaries (`total.mean`, `total.p50`)

### 3.2 Runtime Modes

Two benchmark modes were executed:
- FP16 mode (`--llm_mode fp16`)
- AWQ-mode request (`--llm_mode awq` with quantized directory)

Important implementation caveat:
- On Jetson aarch64, the loader used for these runs detected the AWQ GEMM incompatibility and fell back to FP16 generation. The AWQ-mode results below are therefore FP16 results, not INT4 results. The loader has since been changed to stop with an error on aarch64 instead of falling back.

### 3.3 Integrated End-to-End Run

The integrated pipeline was run with:
- `--compression 192`
- `--profile label_only_eval`
- `--max-new-tokens 4`
- TTS enabled with `piper,silero,pyttsx3`

192 tokens was a working choice made before the sweep was complete. The sweep in Section 4.1 favours 81 or 36 tokens.

## 4. Results

### 4.1 Compression Sweep Results (FP16)

Source: `reports/sweeps/fp16_c576_192_81_36_9_t4_labelonly.json`

| Compression | Accuracy (GT known) | Unknown rate | Mean total time (s) |
|---|---:|---:|---:|
| 576 | 0.2500 | 0.4643 | 0.7471 |
| 192 | 0.3929 | 0.3929 | 0.4428 |
| 81  | 0.5000 | 0.3214 | 0.3654 |
| 36  | 0.5000 | 0.3571 | 0.3464 |
| 9   | 0.4286 | 0.3571 | 0.3727 |

Observation:
- Going from 576 to 36 tokens cuts mean latency from 747 to 346 ms, about 2.2x.
- Best benchmark accuracy among tested settings occurs at 81/36 in this sweep configuration.

### 4.2 Compression Sweep Results (AWQ requested, FP16 executed)

Source: `reports/sweeps/awq_c576_192_81_36_9_t4_labelonly.json`

| Compression | Accuracy (GT known) | Unknown rate | Mean total time (s) |
|---|---:|---:|---:|
| 576 | 0.2500 | 0.6071 | 0.7475 |
| 192 | 0.3214 | 0.4286 | 0.4098 |
| 81  | 0.4643 | 0.3571 | 0.3668 |
| 36  | 0.3929 | 0.3214 | 0.3726 |
| 9   | 0.3214 | 0.4286 | 0.4017 |

Interpretation note:
- Generation ran in FP16 here, so this table says nothing about INT4 speed or accuracy.

### 4.3 Integrated Pipeline + TTS

The full pipeline ran on the Jetson with speech enabled and wrote WAV files through Piper. The report file from that run was not kept, so no latency or accuracy is quoted for it.

## 5. Discussion

1. Compression is an effective lever for latency reduction on Jetson.
2. A small decoding budget (`max_new_tokens=4`) limits how far the model can ramble or echo the prompt.
3. VibeVoice was not usable in the Jetson pipeline, so speech falls back through Piper, Silero and pyttsx3.
4. AWQ INT4 did not run on the Jetson with our Python and PyTorch versions. We have no INT4 measurements.
5. Early LoRA experiments were trained on augmented copies of the evaluation images. Their accuracy is not reported (see `LORA_EXECUTION_STATUS.md`).

## 6. Threats to Validity

1. Dataset size is limited (28 samples), so absolute percentages may vary with larger or more diverse data.
2. Label extraction from generated short text can be sensitive to prompt phrasing.
3. The AWQ-mode sweep ran in FP16, so it cannot support any claim about quantization.
4. The raw JSON for the sweeps in Section 4 was not committed to the repository.

## 7. Conclusion

The pipeline runs end to end on the Jetson, from image to spoken answer. Pooling 576 image tokens down to 36 made it about 2.2x faster, and accuracy on our 28 images rose from 25% to 50%. Generation still takes most of the time, so the language model is where further work should go. The evaluation set is too small to treat these accuracies as precise.

## 8. Reproducibility Checklist

1. Run preflight:
   - `python scripts/jetson_preflight_check.py`
2. Validate integration:
   - `python scripts/validate_integration.py`
3. Run the integrated pipeline:
   - `python scripts/run_integrated.py --labels data/eval/labels.json --compression 192 --profile label_only_eval --max-new-tokens 4 --enable-tts --tts-fallback piper,silero,pyttsx3 --strict-demo --warmup-images 0 --keep-per-sample-wavs --output-dir reports/integrated`
4. Run the FP16 sweep:
   - The command is in `README.md`.
