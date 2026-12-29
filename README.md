# Jetson VQA navigation assistant (COMP4901D)

A camera on a Jetson Orin NX looks at the street, a small vision-language model answers one question ("is the crossing light green?", "are there stairs?", "is something in my way?"), and the answer is spoken aloud. It is a course prototype for low-vision navigation, not something to cross a road with.

- **Write-up:** <https://1brah1.github.io/jetson/>
- **CUDA kernels for pooling and audio checks:** [jetson-vqa-cpp-extensions](https://github.com/1brah1/jetson-vqa-cpp-extensions)
- **Course report:** [`report.md`](report.md)

## How it works

```
camera frame -> SigLIP -> token pooling -> Qwen2.5-0.5B -> label -> speech
                576 tokens  192/81/36/9     up to 4 tokens
```

- **Vision:** `google/siglip-base-patch16-384` gives 576 patch tokens per image.
- **Pooling:** adaptive average pooling on the 24x24 patch grid cuts that to 192, 81, 36 or 9 tokens. It is deterministic and needs no training.
- **Language model:** a linear layer projects the image tokens into Qwen2.5-0.5B-Instruct, which answers with a short label.
- **Speech:** Piper first, then Silero, then pyttsx3.

## What we measured

Jetson Orin NX 16 GB, L4T R35.5.0, FP16, label-only prompt, at most 4 generated tokens, 28 images:

| Image tokens | Mean latency | Accuracy | "Unknown" answers |
|---:|---:|---:|---:|
| 576 (no pooling) | 747 ms | 25% | 46% |
| 192 | 443 ms | 39% | 39% |
| 81 | 365 ms | 50% | 32% |
| **36** | **346 ms** | **50%** | 36% |
| 9 | 373 ms | 43% | 36% |

Going from 576 to 36 tokens made the loop about 2.2x faster, and accuracy went up rather than down. With 28 images, read the accuracy column as a direction, not a precise score.

Most of the time goes to the language model. In a separate 12-image run at 192 tokens, it took about 490 ms of a 550 ms loop.

Two related experiments, whose code and logs are not in this repo:

- A 0.5B model with saliency-based compression to 81 tokens reached 80.75% on 1,621 held-out public images.
- A small MLP classifier on the vision features answered in about 23 ms, against about 241 ms for the LoRA language-model path. Both were timed on a laptop GPU, not the Jetson.

### What didn't work

- **AWQ INT4.** AutoAWQ did not run on the Jetson (aarch64, Python 3.8), so our AWQ attempts fell back to FP16. There is no INT4 result here. The current loader stops with an error on aarch64 instead of silently switching models.
- **Early LoRA runs.** Their training and validation images were augmented copies of the 28 evaluation images, so their accuracy means nothing and we don't quote it. See [`LORA_EXECUTION_STATUS.md`](LORA_EXECUTION_STATUS.md).
- **CUDA preprocessing.** Our kernels were 6-10% faster per operation, but the full loop did not change (550.4 ms with Python, 551.7 ms with CUDA). Details are in the [extensions repo](https://github.com/1brah1/jetson-vqa-cpp-extensions).
- **VibeVoice.** We could not get it usable in the Jetson pipeline, which is why speech uses the fallback chain.

## Run it

On the Jetson, install NVIDIA's PyTorch build for your JetPack version first. `requirements-jetson.txt` leaves out `torch` on purpose. [`AGENTS.md`](AGENTS.md) covers setup and known problems.

```bash
cd ~/VQA_Project-COMP4901D-
source .venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/jetson_preflight_check.py
```

The evaluation images are not in the repo. Put your own under `data/eval/images/` and match the paths in `data/eval/labels.json` ([format](data/eval/README.md)).

One image:

```bash
python scripts/run_once.py \
  --image-path data/eval/images/crosswalk/Crosswalk_2.png \
  --task crosswalk_signal \
  --compression 36 \
  --max_new_tokens 4
```

Whole evaluation set, with speech:

```bash
python scripts/run_integrated.py \
  --labels data/eval/labels.json \
  --compression 36 \
  --profile label_only_eval \
  --max-new-tokens 4 \
  --enable-tts \
  --tts-fallback piper,silero,pyttsx3 \
  --output-dir reports/integrated
```

The token sweep from the table:

```bash
python scripts/benchmark_compression.py \
  --labels data/eval/labels.json \
  --llm_mode fp16 \
  --compression 576 192 81 36 9 \
  --max_new_tokens_eval 4 \
  --prompt_style label_only \
  --out reports/sweeps/fp16_c576_192_81_36_9_t4_labelonly.json
```

Live demo, with the webcam on a laptop and inference on the Jetson:

```bash
# On the Jetson
python scripts/realtime_vqa_server.py --task obstacles --compression 36

# On the laptop: open a tunnel, then start the client in a second terminal
ssh -L 5005:localhost:5005 <user>@<jetson-host>
python scripts/realtime_vqa_client.py --host 127.0.0.1 --port 5005 --interval-ms 800
```

The client needs `opencv-python`, and `pyttsx3` if you want speech.

To train the projection layer, or the full model, use `scripts/train_image_proj_jetson.py`. Supply your own training set: `scripts/create_lora_training_data.py` builds one from the evaluation images, so anything trained on it cannot be scored on them.

## Tests

These run on a normal CPU, without a Jetson or model downloads:

```bash
pip install torch numpy pillow transformers pytest
python -m pytest tests scripts/test_token_compression.py
```

## Repo map

| Path | What's there |
|---|---|
| `src/vision/` | SigLIP encoder and token pooling |
| `src/vlm/` | Model loading, the prefix VLM and an experimental self-speculative decoder |
| `src/tts/` | Speech backends |
| `scripts/` | Runners, benchmarks, training and Jetson helpers |
| `reports/` | LoRA sweep logs and charts ([read the note first](reports/sweeps/README.md)) |
| [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) | Which numbers to trust, and which were withdrawn |
| [`REFERENCES.md`](REFERENCES.md) | Papers and model cards |

The planning notes and outlines in the root are kept as a record of the project; where they disagree with this README, go with the README.

## Who did what

A team project for COMP4901D at HKUST. Ibrahim built the vision side, token pooling, the evaluation framework and the Jetson benchmarks ([notes](ibrahim_outline.md)). Hashim worked on self-speculative decoding and streaming speech ([notes](hashim_outline.md)).

## License

[MIT](LICENSE)
