# 12-Minute Presentation Slide Content (with Live Demo)

Target length: ~12 minutes total, including a 2.5-minute live demo.

Use this as direct copy/paste guidance for each slide (text + images to paste).

## Slide 1 (0:30) Title
Text to add:
- Real-Time VQA Navigation Assistant on Jetson
- COMP4901D Group 9
- Team members + date
- One-line goal: low-latency VQA for assistive navigation on Jetson
Images to paste:
- None (clean title slide)

## Slide 2 (1:00) Problem + Motivation
Text to add:
- Edge VQA matters for visually impaired navigation
- Key constraints: latency, power, memory
- Tasks: crosswalk signal, stairs, obstacles
Images to paste (3 thumbnails in a row):
- data/eval/images/crosswalk/Crosswalk_2.png
- data/eval/images/stairs/Stairs_3.png
- data/eval/images/obstacles/Obstacle_1.png

## Slide 3 (1:00) System Overview
Text to add (pipeline bullets):
- SigLIP encoder (384)
- Token compression 576 -> 192/81/36/9
- Prefix VLM (Qwen2.5-0.5B)
- Label extraction
- TTS (piper, silero, pyttsx3)
Images to paste:
- Build a simple flow diagram directly in PPT with five boxes and arrows

## Slide 4 (1:00) Optimization Objective
Text to add:
- Sweep compression targets: 576, 192, 81, 36, 9
- Measure accuracy_gt_known, unknown rate, latency
- Eval set size: 28 images
Images to paste:
- None (use a small table or bullet list)

## Slide 5 (1:30) Accuracy vs Compression (Benchmark)
Text to add:
- 0.5B FP16: 25% at 576 tokens, 50% at 81 and 36
- Small eval set (28 images), so this shows a direction, not a precise score
- LoRA accuracy is left out: it was trained on copies of the eval images
Images to paste:
- reports/ppt_assets/accuracy_vs_compression.png

## Slide 6 (1:00) Latency and Memory Tradeoffs
Text to add:
- Compression is the main speed lever
- 1.5B on Jetson needs FP32 fallback
Images to paste:
- reports/ppt_assets/latency_vs_compression.png
- reports/ppt_assets/memory_vs_compression.png

## Slide 7 (1:00) Fine-Tuning (LoRA): a data leak
Text to add:
- Trained on augmented copies of the 28 eval images, so its accuracy is not reported
- Latency is still valid: 0.5B + LoRA took 501 ms at 36 tokens, vs 346 ms without
- 1.5B needed FP32 and took 2 to 5.7 s per image
- Lesson: split by source photo before augmenting
Images to paste:
- None

## Slide 8 (1:00) Deployment Constraints and Fixes
Text to add:
- AWQ INT4 did not run on aarch64; those runs fell back to FP16
- VibeVoice not usable on Jetson; Silero fallback
- Hidden-size checks + prompt tightening to reduce errors
Images to paste:
- None

## Slide 9 (0:30) Demo Setup
Text to add:
- Live classification + spoken output
- Input: single image (crosswalk/obstacle/stairs)
- Output: label + response + audio
Images to paste:
- data/eval/images/obstacles/Obstacle_1.png

## Slide 10 (2:30) Live Demo
Text to add:
- Run the demo (camera or sample image)
- Show label output and timing
- Play the audio output
Media to embed:
- `combined_tts.wav` from your own run (audio is not in the repo)
Images to paste:
- None (live demo slide)

## Slide 11 (1:00) Key Takeaways
Text to add:
- Compression is the main speed lever
- Profile first: generation takes most of the loop
- 0.5B is the practical Jetson target
Images to paste:
- None

## Slide 12 (1:00) Next Steps (Post-Prototype)
Text to add:
- More data + stronger evaluation
- Compression refinements (OmniVLM-inspired)
- Event map integration (Morales 2025)
- Speculative decoding tuning (PPSD-inspired)
Images to paste:
- None

## Slide 13 (0:45) References
Text to add (bulleted list):
- SigLIP: Zhai et al., "Sigmoid Loss for Language Image Pre-training" (2023). arXiv:2303.15343
- Qwen2.5: Qwen2.5 Technical Report (2024). arXiv:2412.15115; model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- LoRA: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021). arXiv:2106.09685
- AWQ: Lin et al., "AWQ: Activation-aware Weight Quantization" (2023). arXiv:2306.00978
- Speculative decoding: Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (2022). arXiv:2211.17192
- TTS: Piper (https://github.com/rhasspy/piper), Silero (https://github.com/snakers4/silero-models), VibeVoice (https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B)
- OmniVLM (compression inspiration): add full citation here
- Morales 2025 event map: add full citation here
Images to paste:
- None
