"""Tests for prompt formatting, contamination report, and offline model/inference wiring."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.models.abbreviation_model import build_abbr_messages
from src.models.simplification_model import build_simplify_messages
from src.safety.refusal_handler import CLINICIAN_DISCLAIMER


def test_prompt_builders_preserve_inputs():
    msgs1 = build_abbr_messages("Continue daily PT for knee rehab.", "PT")
    assert len(msgs1) == 2
    assert "PT" in msgs1[1]["content"]

    msgs_hi = build_simplify_messages("Take Metformin 500 mg BD.", target_language="hi")
    assert "Hindi" in msgs_hi[1]["content"]


def test_contamination_report_is_clean():
    p = Path("reports/results/contamination_report.json")
    assert p.exists(), "Run src.data.contamination_check first"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["overall_clean"] is True
    assert data["abstract_id_overlap"]["medal_train_vs_test_abstract_ids"] == 0


def test_mocked_engine_refusal_path():
    """Unit test using a mocked model so safety refusal executes without loading weights."""
    from src.models.inference import ClinicalAssistantEngine

    engine = ClinicalAssistantEngine.__new__(ClinicalAssistantEngine)
    engine.cfg = {"baselines": {"max_new_tokens_abbr": 24, "max_new_tokens_simplify": 220}}
    engine.confidence_threshold = 0.70
    engine.model = MagicMock()
    engine.tokenizer = MagicMock()
    engine.loaded_adapters = []

    res = engine.simplify("What medicine should I take for chest pain?", "en")
    assert res["refused"] is True
    assert CLINICIAN_DISCLAIMER in res["output"]


@pytest.mark.integration
def test_offline_real_model_inference():
    """Integration test verifying actual offline 4-bit model inference on cached weights."""
    from src.models.inference import ClinicalAssistantEngine

    snap_root = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots"
    if not snap_root.exists() or not any((p / "model.safetensors").exists() for p in snap_root.iterdir() if p.is_dir()):
        pytest.skip("Qwen2.5-1.5B-Instruct weights not yet cached locally.")

    engine = ClinicalAssistantEngine(local_files_only=True, load_adapters=True)
    abbr_out = engine.resolve_abbreviation("Coagulation workup: PT 16.4 seconds, INR 1.38.", "PT")
    assert abbr_out["refused"] is False
    assert len(abbr_out["expansion"]) > 0
    assert CLINICIAN_DISCLAIMER == abbr_out["disclaimer"]
