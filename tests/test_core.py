"""CPU-only checks: no Jetson, GPU or model downloads needed."""
import json
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from src.audio_utils import save_wav
from src.classification import classify_and_format, parse_label
from src.vision.token_compression import compress_27x27_tokens, recommended_targets
from src.vlm.llm_loader import infer_expected_hidden_size, load_llm_awq

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("target", [576, 192, 81, 36, 9])
def test_pooling_24x24_grid(target):
    x = torch.randn(2, 576, 8)
    assert target in recommended_targets(576)
    assert compress_27x27_tokens(x, target_tokens=target).shape == (2, target, 8)


def test_pooling_36_tokens_averages_4x4_patches():
    x = torch.randn(1, 576, 3)
    y = compress_27x27_tokens(x, target_tokens=36)
    first_patch = x.view(1, 24, 24, 3)[0, :4, :4].reshape(-1, 3).mean(0)
    assert torch.allclose(y[0, 0], first_patch, atol=1e-6)


def test_pooling_rejects_impossible_target():
    with pytest.raises(ValueError):
        compress_27x27_tokens(torch.randn(1, 576, 4), target_tokens=101)


@pytest.mark.parametrize(
    "task,text,expected",
    [
        ("crosswalk_signal", "Red.", "red"),
        ("crosswalk_signal", "The signal is green", "green"),
        ("crosswalk_signal", "It could be red or green", "unknown"),
        ("stairs", "Yes, stairs ahead", "yes"),
        ("obstacles", "The path is clear", "no"),
        ("obstacles", "!!!!", "unknown"),
    ],
)
def test_parse_label(task, text, expected):
    assert parse_label(task, text) == expected


def test_unreadable_signal_falls_back_to_red():
    label, _ = classify_and_format("crosswalk_signal", "???", avoid_unknown=True)
    assert label == "red"


def test_save_wav(tmp_path):
    out = tmp_path / "a.wav"
    assert save_wav(np.sin(np.linspace(0, 100, 2400)), str(out), sample_rate=24000)
    with wave.open(str(out)) as w:
        assert (w.getframerate(), w.getnframes()) == (24000, 2400)
    assert not save_wav(np.zeros(100), str(tmp_path / "silent.wav"))


def test_expected_hidden_size_matches_logged_models():
    logs = sorted((ROOT / "reports" / "sweeps").glob("*lora*.json"))
    assert len(logs) == 2
    for path in logs:
        identity = json.loads(path.read_text(encoding="utf-8"))["model_identity"]
        assert infer_expected_hidden_size(identity["model_id"]) == identity["hidden_size"]


def test_awq_is_refused_on_aarch64(monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    with pytest.raises(RuntimeError, match="aarch64"):
        load_llm_awq("unused")


def test_eval_labels():
    items = json.loads((ROOT / "data/eval/labels.json").read_text(encoding="utf-8"))["items"]
    assert len(items) == 28
    assert len({i["id"] for i in items}) == 28
    assert {i["task"] for i in items} == {"crosswalk_signal", "stairs", "obstacles"}
