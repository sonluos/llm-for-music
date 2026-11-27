"""Gain-only controls isolating initialization, prompt length and model size.

All DSP, power measurement, schema checks, result formats and failure rules are
reused from feedback.py. The initial gain is a declared naive feed-forward
setting, not an LLM call or a ground-truth gain. Model corrections are never
replaced with Python arithmetic; numeric controllers are separate conditions.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict
from time import perf_counter
from typing import Any, Literal

import torch

from llm_music.baseline_model import extract_json, generate_with_model
from llm_music.feedback import (
    EnergyTarget, FeedbackConfig, FeedbackResult, GenerateFn, _append_measurement,
    _source_id, _validate_params, absolute_band_energies, build_feedback_prompt,
)
from llm_music.proposed_model import build_user_content

CORNERS = {"low": 150.0, "high": 6000.0}
PromptStyle = Literal["long", "compact"]


class DeviceTokenizer:
    """Keep the existing generation helper, moving only tokenizer tensors."""
    def __init__(self, tokenizer: Any, device: torch.device):
        self.tokenizer, self.device = tokenizer, device

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tokenizer, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.tokenizer(*args, **kwargs).to(self.device)


def controlled_initial(waveform: torch.Tensor, sample_rate: int, instruction: str,
                       target: EnergyTarget, config: FeedbackConfig | None = None) -> FeedbackResult:
    """Naive gain=target, same fixed corner for every method; no initial LLM call."""
    start = perf_counter()
    config = config or FeedbackConfig()
    result = FeedbackResult("one_shot", instruction, asdict(target), _source_id(waveform, sample_rate),
                            asdict(config), build_user_content(instruction, waveform, sample_rate),
                            absolute_band_energies(waveform, sample_rate))
    result.setup_seconds = perf_counter() - start
    params = {"effect": target.effect, "freq_hz": CORNERS[target.band], "gain_db": target.delta_db}
    _append_measurement(result, waveform, sample_rate, params, target, config, 0)
    if result.failure_reason is None and not result.success:
        result.failure_reason = "target_not_reached"
    result.total_seconds = perf_counter() - start
    return result


def controlled_prompt(result: FeedbackResult, style: PromptStyle) -> str:
    target = EnergyTarget(**result.target)
    current = result.steps[-1]
    constraint = (f"\nCONTROLLED EXPERIMENT: effect MUST remain {target.effect}, "
                  f"freq_hz MUST remain exactly {CORNERS[target.band]:g}. Change gain_db only. "
                  "Return exactly effect, freq_hz and gain_db, with no extra fields.")
    if style == "long":
        return build_feedback_prompt(result, target) + constraint
    if style != "compact":
        raise ValueError("unknown prompt style")
    # No arithmetic result or recommended next gain is computed in Python.
    # Numbers are displayed to 0.001 dB; objective measurement stays unrounded.
    history = [{"gain_db": round(s["params"]["gain_db"], 3), "measured_db": round(s["delta_db"], 3)}
               for s in result.steps]
    return ("Correct an EQ gain using REAL measured DSP feedback. Each trial uses the original audio.\n"
            f"Request: {result.instruction}\n"
            f"Target measured {target.band}-band change: {target.delta_db:.3f} dB\n"
            f"Current gain: {current['params']['gain_db']:.3f} dB\n"
            f"Actual measured change: {current['delta_db']:.3f} dB\n"
            f"Error (target minus actual): {current['error_db']:.3f} dB\n"
            "A positive error needs a higher gain; a negative error needs a lower gain. "
            "Adjust the CURRENT gain, not the target value. Consider the measured response in these trials:\n"
            + json.dumps(history) + constraint + " Gain must be between -24 and 24 dB. Output JSON only.")


def run_controlled(waveform: torch.Tensor, sample_rate: int, initial: FeedbackResult,
                   method: Literal["llm", "numeric_unit", "numeric_secant"],
                   generate_fn: GenerateFn | None = None, style: PromptStyle = "long") -> FeedbackResult:
    if method not in ("llm", "numeric_unit", "numeric_secant"):
        raise ValueError("unknown controlled method")
    if initial.method != "one_shot" or initial.source_id != _source_id(waveform, sample_rate):
        raise ValueError("initial must match original audio")
    if method == "llm" and generate_fn is None:
        raise ValueError("LLM controller requires an actual generator")
    start = perf_counter()
    result = copy.deepcopy(initial)
    result.method = method
    config, target = FeedbackConfig(**result.config), EnergyTarget(**result.target)
    if result.failure_reason == "target_not_reached":
        result.failure_reason = None
    if result.failure_reason is None and not result.success:
        for stage in range(1, config.max_corrections + 1):
            if method == "llm":
                prompt = controlled_prompt(result, style)
                params = None
                retry_prompt = prompt
                for attempt in range(config.max_retries + 1):
                    started = perf_counter()
                    call = {"stage": stage, "attempt": attempt, "prompt": retry_prompt, "raw": None}
                    try:
                        call["raw"] = generate_fn(retry_prompt)
                        proposal = extract_json(call["raw"])
                        _validate_params(proposal, target, sample_rate)
                        if proposal["freq_hz"] != CORNERS[target.band]:
                            raise ValueError("fixed_corner_violation")
                        params = proposal
                        call.update(valid=True, error=None)
                    except Exception as exc:
                        call.update(valid=False, error=f"{type(exc).__name__}: {exc}")
                    call["seconds"] = perf_counter() - started
                    result.calls.append(call)
                    if params is not None:
                        break
                    retry_prompt = prompt + f"\nInvalid output: {call['raw']}\nError: {call['error']}\nTry a valid JSON again."
                if params is None:
                    result.failure_reason = "invalid_feedback_prediction"
                    break
            else:
                last = result.steps[-1]
                params = copy.deepcopy(last["params"])
                slope = 1.0
                if method == "numeric_secant" and len(result.steps) >= 2:
                    previous = result.steps[-2]
                    gain_diff = last["params"]["gain_db"] - previous["params"]["gain_db"]
                    if abs(gain_diff) > 1e-6:
                        measured_slope = (last["delta_db"] - previous["delta_db"]) / gain_diff
                        if measured_slope > .05:
                            slope = measured_slope
                params["gain_db"] = max(-24., min(24., params["gain_db"] + last["error_db"] / slope))
            if not _append_measurement(result, waveform, sample_rate, params, target, config, stage) or result.success:
                break
        if result.failure_reason is None and not result.success:
            result.failure_reason = "max_corrections_reached"
    result.total_seconds = initial.total_seconds + perf_counter() - start
    return result
