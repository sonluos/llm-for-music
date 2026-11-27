"""Analytical measurements, controller fairness, failure paths and real LLM wiring."""
import json
import math

import pytest
import torch

from llm_music.feedback import (
    BANDS, EnergyTarget, FeedbackConfig, absolute_band_energies,
    build_feedback_prompt, measure_candidate, run_feedback, run_one_shot,
)
from llm_music.apply_effect import apply_predicted_effect


@pytest.fixture
def audio():
    t = torch.arange(44100, dtype=torch.float64) / 44100
    return .1 * torch.sin(2 * math.pi * 200 * t) + .05 * torch.sin(2 * math.pi * 1000 * t)


def proposal(gain=-3., freq=150., effect="low_shelf"):
    return json.dumps({"effect": effect, "freq_hz": freq, "gain_db": gain})


def test_absolute_energy_matches_known_sine_and_power_db(audio):
    energies = absolute_band_energies(audio, 44100)
    assert energies["low"] == pytest.approx(.1 ** 2 / 2, abs=1e-10)
    assert energies["mid"] == pytest.approx(.05 ** 2 / 2, abs=1e-10)
    scaled = absolute_band_energies(audio * .5, 44100)
    assert 10 * math.log10(scaled["low"] / energies["low"]) == pytest.approx(-6.0205999)
    # Relative band fractions would not change under this global scaling.
    assert scaled["low"] / sum(scaled.values()) == pytest.approx(energies["low"] / sum(energies.values()))


def test_eq_gain_is_not_band_change(audio):
    step = measure_candidate(audio, 44100, json.loads(proposal()), EnergyTarget("low", -3), FeedbackConfig())
    assert abs(step["delta_db"] - (-3)) > 1
    assert step["error_db"] == pytest.approx(-3 - step["delta_db"])


def test_feedback_uses_measured_history_and_original_not_cascade(audio):
    target, config = EnergyTarget("low", -3), FeedbackConfig(max_corrections=2, tolerance_db=.001)
    baseline = run_one_shot(audio, 44100, "저음을 3dB 줄여줘", target, config, lambda p: proposal(-1))
    original = audio.clone()
    prompts = []
    def generate(prompt):
        prompts.append(prompt)
        return proposal(-6 if len(prompts) == 1 else -3)
    loop = run_feedback(audio, 44100, baseline, generate_fn=generate)
    assert loop.corrections == 2
    assert loop.steps[0] == baseline.steps[0]
    assert baseline.corrections == 0 and len(baseline.calls) == 1
    assert torch.equal(audio, original)
    for step in loop.steps:
        direct = measure_candidate(audio, 44100, step["params"], target, config)
        assert step["delta_db"] == pytest.approx(direct["delta_db"])
    assert "DSP feedback (measured" in prompts[0]
    assert '"current_params"' in prompts[0] and '"error_db"' in prompts[0]
    assert "저음을 3dB 줄여줘" in prompts[0] and "Audio features:" in prompts[0]
    assert '"stage": 1' in prompts[1]
    # Worse final steps are not replaced with the best historical step.
    assert loop.to_dict()["final_error_db"] == loop.steps[-1]["error_db"]
    cascaded = apply_predicted_effect(apply_predicted_effect(audio, 44100, baseline.steps[0]["params"]),
                                     44100, loop.steps[-1]["params"])
    assert abs(absolute_band_energies(cascaded, 44100)["low"] - loop.steps[-1]["energies"]["low"]) > 1e-6


def test_early_stop_calls_no_feedback_when_initial_is_good(audio):
    initial = run_one_shot(audio, 44100, "cut low energy", EnergyTarget("low", 0),
                           generate_fn=lambda p: proposal(0))
    assert initial.success
    loop = run_feedback(audio, 44100, initial, generate_fn=lambda p: pytest.fail("must not call"))
    assert loop.success and loop.corrections == 0


def test_invalid_initial_is_shared_failure_and_retries_are_bounded(audio):
    initial = run_one_shot(audio, 44100, "cut", EnergyTarget("low", -3),
                           FeedbackConfig(max_retries=1), lambda p: "no JSON")
    assert len(initial.calls) == 2 and not initial.steps and not initial.success
    for method in ("llm_feedback", "deterministic"):
        loop = run_feedback(audio, 44100, initial, method, lambda p: pytest.fail("must not call"))
        assert loop.failure_reason == "invalid_initial_prediction" and not loop.success


@pytest.mark.parametrize("raw", [proposal(effect="high_shelf"), proposal(gain=25),
                                 '{"effect": [], "freq_hz": 100, "gain_db": -3}',
                                 '{"effect":"low_shelf","freq_hz":100,"gain_db":NaN}'])
def test_invalid_feedback_records_failure_without_target_substitution(audio, raw):
    initial = run_one_shot(audio, 44100, "cut", EnergyTarget("low", -3), generate_fn=lambda p: proposal(-1))
    loop = run_feedback(audio, 44100, initial, generate_fn=lambda p: raw)
    assert loop.failure_reason == "invalid_feedback_prediction"
    assert len(loop.calls) == 3 and loop.corrections == 0 and not loop.success
    assert loop.steps == initial.steps
    assert not loop.calls[-1]["valid"]


def test_valid_retry_is_recorded_and_then_measured(audio):
    initial = run_one_shot(audio, 44100, "cut", EnergyTarget("low", -3),
                           FeedbackConfig(max_corrections=1), lambda p: proposal(-1))
    outputs = iter(["invalid", proposal(-5)])
    loop = run_feedback(audio, 44100, initial, generate_fn=lambda p: next(outputs))
    assert len(loop.calls) == 3 and loop.corrections == 1
    assert loop.calls[-2]["error"] and loop.calls[-1]["valid"]


def test_low_energy_is_flagged_before_model_call():
    initial = run_one_shot(torch.zeros(44100), 44100, "cut", EnergyTarget("low", -3),
                           generate_fn=lambda p: pytest.fail("must not call"))
    assert initial.failure_reason == "insufficient_target_band_energy"
    assert initial.to_dict()["final_error_db"] is None and not initial.calls


def test_clipping_is_failure_and_not_normalized(audio):
    large = audio * 6
    step = measure_candidate(large, 44100, json.loads(proposal(24, 500)), EnergyTarget("low", 6), FeedbackConfig())
    assert step["peak"] > 1 and step["clipping"]
    initial = run_one_shot(large, 44100, "boost", EnergyTarget("low", 6), generate_fn=lambda p: proposal(24, 500))
    assert not initial.success and initial.failure_reason == "clipping"


def test_deterministic_is_separate_and_same_evaluation_budget(audio):
    initial = run_one_shot(audio, 44100, "cut", EnergyTarget("low", -3), generate_fn=lambda p: proposal(-1, 250))
    loop = run_feedback(audio, 44100, initial, "deterministic", generate_fn=lambda p: pytest.fail("no LLM"))
    assert abs(loop.steps[-1]["error_db"]) < abs(initial.steps[0]["error_db"])
    assert loop.corrections <= 3 and len(loop.calls) == 1
    for prev, cur in zip(loop.steps, loop.steps[1:]):
        assert cur["params"]["gain_db"] == pytest.approx(prev["params"]["gain_db"] + prev["error_db"])
        assert cur["params"]["freq_hz"] == prev["params"]["freq_hz"]


def test_reuse_wrong_source_and_invalid_configuration_rejected(audio):
    initial = run_one_shot(audio, 44100, "cut", EnergyTarget("low", -3), generate_fn=lambda p: proposal(-1))
    with pytest.raises(ValueError, match="same original"):
        run_feedback(audio * .9, 44100, initial)
    for kwargs in ({"max_corrections": -1}, {"max_retries": 1.5}, {"tolerance_db": float("nan")}):
        with pytest.raises(ValueError):
            FeedbackConfig(**kwargs)
    with pytest.raises(ValueError):
        absolute_band_energies(audio, 16000)


def test_dsp_failures_preserve_attempted_params_and_consume_budget(audio, monkeypatch):
    initial = run_one_shot(audio, 44100, "cut", EnergyTarget("low", -3), generate_fn=lambda p: proposal(-1))
    def broken(*args):
        raise RuntimeError("test DSP failure")
    monkeypatch.setattr("llm_music.feedback.apply_predicted_effect", broken)
    loop = run_feedback(audio, 44100, initial, generate_fn=lambda p: proposal(-5))
    assert loop.corrections == 1 and loop.to_dict()["dsp_evaluations"] == 2
    assert loop.failure_reason.startswith("measurement_failure:")
    assert loop.measurement_attempts[-1]["params"]["gain_db"] == -5
    assert not loop.measurement_attempts[-1]["valid"] and not loop.success


def test_zero_correction_budget_keeps_initial_measurement(audio):
    initial = run_one_shot(audio, 44100, "cut", EnergyTarget("low", -3),
                           FeedbackConfig(max_corrections=0), lambda p: proposal(-1))
    loop = run_feedback(audio, 44100, initial, generate_fn=lambda p: pytest.fail("zero budget"))
    assert loop.failure_reason == "max_corrections_reached"
    assert loop.corrections == 0 and loop.steps == initial.steps


@pytest.mark.integration
def test_actual_qwen_receives_dsp_feedback(audio):
    # Controlled valid initial candidate ensures the real corrective LLM is called.
    initial = run_one_shot(audio, 44100, "Reduce low-band energy by 3 dB", EnergyTarget("low", -3),
                           FeedbackConfig(max_corrections=1), lambda p: proposal(-1, 150))
    result = run_feedback(audio, 44100, initial)
    assert len(result.calls) > len(initial.calls)
    assert result.calls[1]["raw"] is not None
    assert "measured_delta_db" in result.calls[1]["prompt"]
    # Real model errors are valid observations, never asserted to be improvements.
    for step in result.steps:
        assert math.isfinite(step["error_db"])
