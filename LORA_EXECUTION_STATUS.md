# LoRA fine-tuning: what happened

**Accuracy results withdrawn.** The training and validation sets were made by rotating and brightening the 28 evaluation images (`scripts/create_lora_training_data.py`). Every LoRA model was then scored on those same 28 images, so the scores measure memorisation. They are no longer quoted anywhere in the docs.

## What we did (31 March 2026)

- Built 105 training and 35 validation samples from the 28 evaluation images.
- Rewrote `scripts/finetune_lora_vqa.py`, because the first version ignored the image tokens.
- Fixed `scripts/test_lora_local.py` so it loads the trained `image_proj.pt`.
- Fine-tuned Qwen2.5-0.5B and 1.5B for 3 epochs on a CUDA PC and copied the adapters to the Jetson.

Training loss fell close to zero on both models. With this little data, that is a sign of memorising.

## What still holds

- **The 0.5B adapter loads and runs on the Jetson.** At 36 tokens it took 501 ms per image, against 346 ms without LoRA.
- **The 1.5B model is too slow for this use.** It needed FP32 on the Jetson and took about 2 to 5.7 seconds per image.
- **PEFT versions matter.** The 1.5B adapter was trained with PEFT 0.18.1 and first answered only "unknown" on the Jetson, which had 0.13.2. A version mismatch is the likely cause.

Latency and memory logs are in [`reports/sweeps/`](reports/sweeps/README.md).

## Doing it properly

Train on images that share nothing with the evaluation set, and split by source photo before augmenting. A later 0.5B run on public images reached 80.75% on 1,621 held-out images; its code and logs are not in this repo.
