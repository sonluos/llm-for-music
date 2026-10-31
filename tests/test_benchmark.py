"""Ensure the smoke experiment has independent audio and balanced valid targets."""
import importlib.util
from pathlib import Path

import torch
from llm_music.baseline_model import validate_effect_params

spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).parents[1] / "scripts" / "benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_benchmark_has_balanced_valid_targets_and_disjoint_audio():
    train, test = benchmark.make_cases("train"), benchmark.make_cases("test")
    assert len(train) == len(test) == 12
    assert len({c["target"]["effect"] for c in test}) == 6
    for cases in (train, test):
        assert all(validate_effect_params(c["target"]) for c in cases)
        assert all(torch.isfinite(c["waveform"]).all() for c in cases)
    assert not {c["instruction"] for c in train} & {c["instruction"] for c in test}
    assert all(not torch.equal(a["waveform"], b["waveform"]) for a in train for b in test)
    assert all(torch.equal(a["waveform"], b["waveform"]) for a, b in zip(test, benchmark.make_cases("test")))
