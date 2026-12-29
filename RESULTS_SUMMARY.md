# Results summary

Which numbers in this project to use, and which to ignore.

## Use these

**Token sweep on the Jetson Orin NX** (Qwen2.5-0.5B, FP16, label-only prompt, at most 4 new tokens, 28 images):

| Image tokens | Mean latency | Accuracy | Unknown rate |
|---:|---:|---:|---:|
| 576 | 747 ms | 25.0% | 46.4% |
| 192 | 443 ms | 39.3% | 39.3% |
| 81 | 365 ms | 50.0% | 32.1% |
| 36 | 346 ms | 50.0% | 35.7% |
| 9 | 373 ms | 42.9% | 35.7% |

The raw JSON for this sweep was not committed (`reports/` was gitignored). The README has the command that produces it.

**Python against CUDA preprocessing** (12 images, 192 tokens): 550.4 ms against 551.7 ms for the full loop, so no end-to-end gain. The raw logs are in [jetson-vqa-cpp-extensions](https://github.com/1brah1/jetson-vqa-cpp-extensions).

## Don't use these

- **LoRA accuracies on the 28 images.** Training and validation used augmented copies of the same images. This covers every accuracy in `reports/sweeps/*lora*.json`. Their latency and memory figures are unaffected.
- **The integrated "tuned" run of 31 March.** The report file was not kept, so its latency and accuracy can't be checked. They have been removed from the docs.
- **AWQ as an INT4 result.** Those runs fell back to FP16 on the Jetson.
- **Latency targets and example outputs** in the planning notes. They were goals or format samples, not measurements.

## Early baseline

The first full run (30 March, 28 images) scored 46.4% (13/28), with a mean latency of 1008 ms and a median of 616 ms. Its raw report was not committed either, so treat it as background.

To summarise a run of your own saved as `reports/vqa_results.json`:

```bash
python analyze_results.py
python create_dashboard.py
```
