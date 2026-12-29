# Quick Return Guide — LoRA Training Status

> **Historical note.** This was a hand-over note written while training ran on 31 March 2026. Training has finished and its accuracy results were withdrawn because the training images were copies of the evaluation images. See [`LORA_EXECUTION_STATUS.md`](LORA_EXECUTION_STATUS.md).

---

## ✅ What's Done

1. **Data Prep** — 105 training + 35 validation samples created ✓
2. **Dependencies** — PEFT, PyTorch, transformers installed ✓  
3. **Scripts** — 4 new implementations created and tested ✓
4. **Demo Tool** — `scripts/demo_lora_showcase.py` ready for side-by-side comparison ✓
5. **SSH** — Jetson connectivity verified with `id_ed25519_jetson` key ✓

---

## What was running

```
Training Phase 2: LoRA Fine-Tuning
├─ Model: Qwen 1.5B (FP16) with LoRA (rank=8)
├─ Trainable: 1.089M params (0.0705%)
├─ Data: 105 train + 35 val images
├─ Progress: Image encoding → training batches
└─ Expected duration: 90–120 min total
```

---

## 📋 Next Steps (When Training Completes)

### Step 1: Check Training Completed (2 min)
```powershell
# Check if adapter was saved
Test-Path models/lora_accessibility_vqa/adapter_model.bin
# Should return: True
```

### Step 2: Validate Locally on Eval Set (10 min)
```bash
python scripts/test_lora_local.py
# Output: reports/lora_validation_local.json
# Then analyze results:
python scripts/analyze_lora_results.py
# Success criteria: accuracy >= 0.55 (55%), bang_rate = 0.0
```

### Step 3: Demo Side-by-Side Comparison (5 min)
```bash
python scripts/demo_lora_showcase.py --samples 10
# Shows baseline vs LoRA predictions on 10 random images
# Look for changes in predictions (improvement indicators)
```

### Step 4: Deploy to Jetson (If local validation passes, 20–30 min)
```bash
# Option A: Direct transfer (faster)
scp -i ~/.ssh/id_ed25519_jetson -r models/lora_accessibility_vqa comp4901d@<jetson-ip>:~/VQA_Project-COMP4901D-/models/

# Option B: Verify first
python scripts/run_integrated_lora.py --labels data/eval/labels.json --compression 192 --lora-adapter models/lora_accessibility_vqa --max-new-tokens 12
# Runs the same script on this PC; it does not simulate the Jetson
```

### Step 5: Full Jetson Eval (If needed, 30–60 min)
```bash
ssh -i ~/.ssh/id_ed25519_jetson comp4901d@<jetson-ip> << 'EOF'
cd ~/VQA_Project-COMP4901D-
source .venv/bin/activate
python scripts/run_integrated_lora.py --labels data/eval/labels.json --compression 192 --lora-adapter models/lora_accessibility_vqa --max-new-tokens 12 --output-dir reports/lora_jetson_eval
EOF
```

---

## ✅ Success Criteria

| Phase | Target | Success | Location |
|-------|--------|---------|----------|
| Local Validation | ≥55% accuracy | 0 degeneration | `reports/lora_validation_local.json` |
| Demo | Show improvement | Changes in predictions | stdout |
| Jetson Deploy | ≥53% accuracy (allow 2% drop) | Complete without errors | `reports/lora_jetson_eval/` |

---

## 🐛 If Training Failed

**Check these in order:**

1. **Terminal is still running?**
   ```powershell
   Get-Process | grep python
   ```

2. **GPU memory issue?**
   - Check `nvidia-smi` for memory
   - Restart with: `python scripts/finetune_lora_vqa.py --epochs 2 --output-dir models/lora_accessibility_vqa`

3. **Encoder error?**
   - Already fixed in script (uses `.from_pretrained()` with device/dtype)

4. **Compression error?**
   - Already fixed (uses `target_tokens=192`)
   - Check: `src/vision/token_compression.py` function signature

---

## 📊 Key Results Files (After Success)

- **Local Validation:** `reports/lora_validation_local.json` (per-task accuracy)
- **Jetson Validation:** `reports/lora_jetson_eval/` (if deployed)
- **LoRA Weights:** `models/lora_accessibility_vqa/` (adapter_model.bin + config)

---

## 🎤 Demo Ready

Pre-built demo script is ready:

```bash
# Show side-by-side comparison of 10 random images
python scripts/demo_lora_showcase.py --samples 10

# Or filter by task
python scripts/demo_lora_showcase.py --task crosswalk_signal --samples 5

# With custom compression
python scripts/demo_lora_showcase.py --compression 192 --samples 15
```
