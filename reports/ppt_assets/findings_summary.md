# Findings Summary (Compression Benchmarks)

## Goal
- Pool SigLIP patch tokens (576 -> 192/81/36/9) to lower end-to-end latency without losing accuracy.
- Keep answers short so they are quick to generate and easy to parse.

## System constraints (Jetson)
- Memory and latency limits on Jetson Orin NX require smaller models and shorter generations.
- AWQ does not run on aarch64. The AWQ-requested sweep fell back to FP16, so there is no INT4 result.
- VibeVoice was not usable in the Jetson pipeline; speech uses Piper, Silero, then pyttsx3.

## Approach
- Deterministic token compression before VLM inference to trade resolution for speed.
- Short fixed-length outputs to reduce unknowns and parsing errors.
- LoRA adapters were tried, but their accuracy is withheld (see Notes).

## Key benchmark findings
| Series | Best accuracy (GT known) | Compression | Best total mean (ms) | Compression |
|---|---:|---:|---:|---:|
| 0.5B AWQ requested (ran as FP16) | 0.464 | 81 | 366.8 | 81 |
| 0.5B FP16 | 0.500 | 36 | 346.4 | 36 |
| 0.5B FP16 + LoRA | n/a | n/a | 479.0 | 9 |
| 1.5B FP16 | 0.000 | 9 | 679.6 | 9 |
| 1.5B FP16 + LoRA | n/a | n/a | 1954.9 | 9 |

## Notes
- Note: 1.5B FP16 produced 0 accuracy across compressions (likely model or prompt instability on device).
- LoRA accuracy is withheld: the adapters were trained on augmented copies of the 28 evaluation images. Their latency and memory are valid.

## Charts generated
- accuracy_vs_compression.png
- unknown_rate_vs_compression.png
- latency_vs_compression.png
- memory_vs_compression.png
