"""Actual 3B one-shot initialization and a measurement-blind revision control.

Feedback uses the previously selected compact controller unchanged. The blind
condition has the same correction budget but never receives processed energies,
measured dB, signed errors, success/failure labels or measurement histories.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict
from time import perf_counter
from typing import Any

import torch

from llm_music.baseline_model import extract_json
from llm_music.feedback import (
    BANDS, EnergyTarget, FeedbackConfig, FeedbackResult, GenerateFn,
    _append_measurement, _source_id, _validate_params, absolute_band_energies,
)
from llm_music.feedback_controlled import CORNERS
from llm_music.llm_input import extract_feature_vector


def _constraint(target: EnergyTarget) -> str:
    return (f"Use exactly effect={target.effect}, freq_hz={CORNERS[target.band]:g}. "
            "Choose gain_db between -24 and 24. Return ONLY a JSON object with "
            "effect, freq_hz, gain_db. Do not change the effect or fixed corner.")


def _request(prompt: str, result: FeedbackResult, target: EnergyTarget, sample_rate: int,
             config: FeedbackConfig, generate_fn: GenerateFn, stage: int) -> dict[str, Any] | None:
    current_prompt = prompt
    for attempt in range(config.max_retries + 1):
        start = perf_counter()
        call: dict[str, Any] = {"stage": stage, "attempt": attempt, "prompt": current_prompt, "raw": None}
        params = None
        try:
            call["raw"] = generate_fn(current_prompt)
            candidate = extract_json(call["raw"])
            _validate_params(candidate, target, sample_rate)
            if candidate["freq_hz"] != CORNERS[target.band]:
                raise ValueError("fixed_corner_violation")
            params = candidate
            call.update(valid=True, error=None)
        except Exception as exc:
            call.update(valid=False, error=f"{type(exc).__name__}: {exc}")
        call["seconds"] = perf_counter() - start
        result.calls.append(call)
        if params is not None:
            return params
        current_prompt = prompt + f"\nInvalid JSON/parameters: {call['raw']}\nValidation: {call['error']}\nTry again."
    result.failure_reason = "invalid_initial_prediction" if stage == 0 else "invalid_revision_prediction"
    return None


def predict_once(waveform: torch.Tensor, sample_rate: int, instruction: str, target: EnergyTarget,
                 generate_fn: GenerateFn, config: FeedbackConfig | None = None) -> FeedbackResult:
    """Original features -> actual model JSON, BEFORE any processed-audio feedback."""
    start = perf_counter()
    config = config or FeedbackConfig()
    original_energies = absolute_band_energies(waveform, sample_rate)
    features = extract_feature_vector(waveform, sample_rate)
    # Raw Hz features, not Nyquist-normalized values with ambiguous Hz labels.
    readable = {k: round(v, 6) for k, v in features.items()}
    prompt = ("Predict one EQ setting for the ORIGINAL audio and user's request.\n"
              f"Request: {instruction}\n"
              "Original audio features (Hz fields are in actual Hz; energy fractions are original band shares): "
              + json.dumps(readable, ensure_ascii=False) +
              f"\nGoal: actual absolute {target.band}-band energy change {target.delta_db:+g} dB "
              f"over {BANDS[target.band]} Hz, relative to the original audio. "
              "EQ gain and measured band-energy change are not necessarily equal. "
              "Choose a gain to achieve the requested energy change. "
              "No processed-audio measurements are available.\n" + _constraint(target))
    result = FeedbackResult("one_shot", instruction, asdict(target), _source_id(waveform, sample_rate),
                            asdict(config), prompt, original_energies)
    result.setup_seconds = perf_counter() - start
    floor = max(config.min_energy, sum(original_energies.values()) * config.min_energy_fraction)
    if original_energies[target.band] <= floor:
        result.failure_reason = "insufficient_target_band_energy"
    elif waveform.abs().max().item() >= config.peak_limit:
        result.failure_reason = "input_clipping"
    else:
        params = _request(prompt, result, target, sample_rate, config, generate_fn, 0)
        if params is not None:
            _append_measurement(result, waveform, sample_rate, params, target, config, 0)
    if result.failure_reason is None and not result.success:
        result.failure_reason = "target_not_reached"
    result.total_seconds = perf_counter() - start
    return result


def blind_prompt(result: FeedbackResult) -> str:
    """Deliberately read only parameters, never measured outputs/errors/energies."""
    target = EnergyTarget(**result.target)
    current_gain = result.steps[-1]["params"]["gain_db"]
    history = [{"gain_db": s["params"]["gain_db"]} for s in result.steps]
    return ("Refine an EQ gain for the same original audio. Each trial uses the original audio.\n"
            f"Request: {result.instruction}\n"
            f"Target measured {target.band}-band change: {target.delta_db:.3f} dB\n"
            f"Current gain: {current_gain:.3f} dB\n"
            "Actual measured change: unavailable\nError (target minus actual): unavailable\n"
            "No processed-audio measurements are supplied. Choose another gain using the request "
            "and these previous parameter proposals only:\n" + json.dumps(history) + "\n" + _constraint(target))


def run_blind(waveform: torch.Tensor, sample_rate: int, initial: FeedbackResult,
              generate_fn: GenerateFn) -> FeedbackResult:
    """Budget-matched revisions without quantitative DSP feedback to the LLM.

    The evaluator applies the same early-stop rule as all other controllers.
    This does not transmit error values or a failed/successful label to the model.
    """
    if initial.method != "one_shot" or initial.source_id != _source_id(waveform, sample_rate):
        raise ValueError("initial must match the original audio")
    start = perf_counter()
    result = copy.deepcopy(initial)
    result.method = "blind_revision"
    config, target = FeedbackConfig(**result.config), EnergyTarget(**result.target)
    if result.failure_reason == "target_not_reached":
        result.failure_reason = None
    if result.failure_reason is None and not result.success:
        for stage in range(1, config.max_corrections + 1):
            params = _request(blind_prompt(result), result, target, sample_rate, config, generate_fn, stage)
            if params is None or not _append_measurement(result, waveform, sample_rate, params, target, config, stage):
                break
            if result.success:
                break
        if result.failure_reason is None and not result.success:
            result.failure_reason = "max_corrections_reached"
    result.total_seconds = initial.total_seconds + perf_counter() - start
    return result
