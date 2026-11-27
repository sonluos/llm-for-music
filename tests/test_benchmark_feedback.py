"""Fixed data design and honest aggregate denominators for feedback experiments."""
import copy
import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location("benchmark_feedback", Path(__file__).parents[1] / "scripts/benchmark_feedback.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_manifest_is_fixed_diverse_and_smoke_covers_six_profiles():
    manifest = benchmark.make_manifest()
    assert manifest == benchmark.make_manifest()
    assert len(manifest) == 36
    assert len([c for c in manifest if c["smoke"]]) == 6
    assert len({c["profile"] for c in manifest if c["smoke"]}) == 6
    assert {c["target_db"] for c in manifest} == {-6., -3., 3., 6.}
    assert all(c["sample_rate"] == 44100 and 1 <= c["duration_seconds"] <= 3 for c in manifest)
    ids = []
    for c in manifest:
        audio = benchmark.synthesize(c)
        assert torch.isfinite(audio).all() and audio.abs().max() < .4
        ids.append(audio.numpy().tobytes())
    assert len(set(ids)) == 36


def test_summary_never_counts_missing_or_invalid_output_as_success():
    row = {"final_error_db": None, "steps": [], "calls": [{"valid": False}], "success": False,
           "failure_reason": "invalid_initial_prediction", "corrections": 0, "total_seconds": 2.,
           "initial_inference_seconds": 2., "feedback_inference_seconds": 0.,
           "dsp_measurement_seconds": 0., "dsp_evaluations": 0}
    records = [{"results": {m: copy.deepcopy(row) for m in benchmark.METHODS}}]
    summary = benchmark.summarize(records)
    for m in benchmark.METHODS:
        assert summary[m]["success_rate_pct"] == 0
        assert summary[m]["failure_rate_pct"] == 100
        assert summary[m]["mae_db"] is None
        assert summary[m]["measured_endpoints"] == 0
        assert summary[m]["success_sensitivity_pct"]["0.5"] == 0
