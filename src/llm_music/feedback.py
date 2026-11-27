"""Measured band-energy EQ feedback; each candidate is applied to ORIGINAL audio.

LLM correction is a real model call with measured DSP feedback. The optional
deterministic controller is a separately labelled gain += error comparator.
No output normalization, gain compensation, target substitution, or best-step
selection is performed. The last measured candidate is the reported endpoint.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any, Callable, Literal

import torch

from llm_music.apply_effect import apply_predicted_effect
from llm_music.baseline_model import extract_json, generate_from_user_content, validate_effect_params
from llm_music.features import band_energy
from llm_music.proposed_model import build_user_content

BANDS = {"low": (20.0, 250.0), "mid": (250.0, 4000.0), "high": (4000.0, 20000.0)}
GenerateFn = Callable[[str], str]


@dataclass(frozen=True)
class EnergyTarget:
    band: Literal["low", "high"]
    delta_db: float

    def __post_init__(self) -> None:
        if self.band not in ("low", "high") or not math.isfinite(self.delta_db):
            raise ValueError("Target must be a finite dB change in low or high band")

    @property
    def effect(self) -> str:
        return "low_shelf" if self.band == "low" else "high_shelf"


@dataclass(frozen=True)
class FeedbackConfig:
    max_corrections: int = 3  # in ADDITION to the shared initial DSP evaluation
    tolerance_db: float = 0.5
    max_retries: int = 1  # at most two generation attempts per proposal
    min_energy: float = 1e-12  # absolute band mean-square energy, full scale = 1
    min_energy_fraction: float = 1e-8
    peak_limit: float = 1.0

    def __post_init__(self) -> None:
        for name in ("max_corrections", "max_retries"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("tolerance_db", "min_energy", "min_energy_fraction", "peak_limit"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass
class FeedbackResult:
    method: str
    instruction: str
    target: dict[str, Any]
    source_id: str
    config: dict[str, Any]
    original_features_prompt: str
    original_energies: dict[str, float]
    steps: list[dict[str, Any]] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    measurement_attempts: list[dict[str, Any]] = field(default_factory=list)
    failure_reason: str | None = None
    setup_seconds: float = 0.0
    total_seconds: float = 0.0

    @property
    def corrections(self) -> int:
        return max(0, len(self.measurement_attempts) - 1)

    @property
    def success(self) -> bool:
        return bool(self.steps and self.failure_reason is None and
                    abs(self.steps[-1]["error_db"]) <= self.config["tolerance_db"] and
                    not self.steps[-1]["clipping"])

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(success=self.success, corrections=self.corrections,
                      final_error_db=self.steps[-1]["error_db"] if self.steps else None,
                      initial_inference_seconds=sum(c["seconds"] for c in self.calls if c["stage"] == 0),
                      feedback_inference_seconds=sum(c["seconds"] for c in self.calls if c["stage"] > 0),
                      dsp_measurement_seconds=sum(s["seconds"] for s in self.measurement_attempts),
                      generation_attempts=len(self.calls), dsp_evaluations=len(self.measurement_attempts))
        return result


def _validate_audio(waveform: torch.Tensor, sample_rate: int) -> None:
    if waveform.ndim != 1 or waveform.numel() == 0 or not waveform.is_floating_point():
        raise ValueError("Expected nonempty 1D floating point waveform")
    if not torch.isfinite(waveform).all():
        raise ValueError("Audio contains NaN or Inf")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 40000:
        raise ValueError("Fixed 20 kHz measurement band requires sample_rate >= 40000 Hz")


def absolute_band_energies(waveform: torch.Tensor, sample_rate: int) -> dict[str, float]:
    """Rectangular full-record FFT, half-open fixed bands, no normalization by total.

    E = 2/N**2 * sum(abs(rfft(x))[band]**2). Bands exclude DC and Nyquist;
    E is that band's mean-square contribution (Parseval). Ratios are power dB.
    Float64 analysis reduces small-energy numerical error; no analysis window
    or cropping is introduced. This reuses features.band_energy's FFT/bin rules.
    """
    _validate_audio(waveform, sample_rate)
    energies = band_energy(waveform.detach().to(torch.float64), sample_rate, tuple(BANDS.values()))
    return dict(zip(BANDS, (energies * (2.0 / waveform.numel() ** 2)).cpu().tolist()))


def _source_id(waveform: torch.Tensor, sample_rate: int) -> str:
    data = waveform.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy().tobytes()
    return hashlib.sha256(str(sample_rate).encode() + data).hexdigest()


def _validate_params(params: Any, target: EnergyTarget, sample_rate: int) -> None:
    if not validate_effect_params(params):
        raise ValueError("invalid_schema_or_range")
    if params["effect"] != target.effect:
        raise ValueError(f"wrong_effect: expected {target.effect}")
    if params["freq_hz"] >= sample_rate / 2:
        raise ValueError("frequency_at_or_above_nyquist")


def measure_candidate(waveform: torch.Tensor, sample_rate: int, params: dict[str, Any],
                      target: EnergyTarget, config: FeedbackConfig,
                      original_energies: dict[str, float] | None = None) -> dict[str, Any]:
    """Apply once to original audio, preserving duration, rate, scale and transients."""
    start = perf_counter()
    _validate_audio(waveform, sample_rate)
    _validate_params(params, target, sample_rate)
    before = original_energies or absolute_band_energies(waveform, sample_rate)
    floor = max(config.min_energy, sum(before.values()) * config.min_energy_fraction)
    if before[target.band] <= floor:
        raise ValueError("insufficient_target_band_energy")
    processed = apply_predicted_effect(waveform, sample_rate, params)
    if processed.shape != waveform.shape or not torch.isfinite(processed).all():
        raise ValueError("invalid_dsp_output")
    after = absolute_band_energies(processed, sample_rate)
    if after[target.band] <= config.min_energy:
        raise ValueError("insufficient_processed_band_energy")
    changes = {name: 10 * math.log10(after[name] / before[name])
               if before[name] > floor and after[name] > config.min_energy else None for name in BANDS}
    delta = changes[target.band]
    peak = processed.abs().max().item()
    return {"params": copy.deepcopy(params), "energies": after, "band_changes_db": changes,
            "delta_db": delta, "error_db": target.delta_db - delta,
            "peak": peak, "clipping": peak >= config.peak_limit,
            "off_target_mean_abs_db": sum(abs(v) for k, v in changes.items()
                                            if k != target.band and v is not None) /
            max(1, sum(v is not None for k, v in changes.items() if k != target.band)),
            "seconds": perf_counter() - start}


def _task_prompt(target: EnergyTarget) -> str:
    return (f"\nTask: achieve an ACTUAL absolute {target.band}-band energy change of {target.delta_db} dB. "
            f"Measurement band Hz: {BANDS[target.band]} (lower inclusive, upper exclusive). "
            "This is a measured energy target, NOT a request to copy that number into EQ gain. "
            f"Use only {target.effect}. Return exactly "
            f'{{"effect":"{target.effect}","freq_hz":<number>,"gain_db":<number>}}. '
            "Choose corner frequency and gain. freq_hz must be 20..20000 Hz and gain_db -24..24 dB. "
            "Every candidate will be applied once to the ORIGINAL signal; there is no accumulated EQ.")


def build_feedback_prompt(result: FeedbackResult, target: EnergyTarget) -> str:
    """LLM sees original features, current measured result, signed error and history."""
    history = [{k: s[k] for k in ("stage", "params", "delta_db", "error_db", "band_changes_db", "clipping")}
               for s in result.steps]
    latest = history[-1]
    return (result.original_features_prompt + _task_prompt(target) +
            "\nDSP feedback (measured, not an estimate):\n" +
            json.dumps({"target_db": target.delta_db, "current_params": latest["params"],
                        "measured_delta_db": latest["delta_db"], "error_db": latest["error_db"],
                        "error_definition": "target_db - measured_delta_db",
                        "original_absolute_band_energies": result.original_energies,
                        "history": history}, ensure_ascii=False, allow_nan=False) +
            "\nPropose a NEW complete parameter JSON using these measurements. "
            "A positive error means the measured change must increase; a negative error means it must decrease. "
            "Consider previous errors and avoid unnecessary changes in other bands. Output JSON only.")


def _propose(prompt: str, target: EnergyTarget, sample_rate: int, config: FeedbackConfig,
             generate_fn: GenerateFn, result: FeedbackResult, stage: int) -> dict[str, Any] | None:
    retry_prompt = prompt
    for attempt in range(config.max_retries + 1):
        start = perf_counter()
        record: dict[str, Any] = {"stage": stage, "attempt": attempt, "prompt": retry_prompt, "raw": None}
        try:
            raw = generate_fn(retry_prompt)
            record["raw"] = raw
            params = extract_json(raw)
            _validate_params(params, target, sample_rate)
            record.update(valid=True, error=None)
        except Exception as exc:
            # Infrastructure errors are logged as failures too, never replaced by a rule/model.
            record.update(valid=False, error=f"{type(exc).__name__}: {exc}")
        record["seconds"] = perf_counter() - start
        result.calls.append(record)
        if record["valid"]:
            return params
        retry_prompt = prompt + "\nYour previous output was invalid: " + str(record["raw"]) + \
            "\nValidation error: " + record["error"] + "\nReturn a valid complete JSON for the requested shelf effect."
    result.failure_reason = "invalid_initial_prediction" if stage == 0 else "invalid_feedback_prediction"
    return None


def _append_measurement(result: FeedbackResult, waveform: torch.Tensor, sample_rate: int,
                        params: dict[str, Any], target: EnergyTarget, config: FeedbackConfig,
                        stage: int) -> bool:
    start = perf_counter()
    attempt = {"stage": stage, "params": copy.deepcopy(params), "valid": False, "error": None}
    try:
        step = measure_candidate(waveform, sample_rate, params, target, config, result.original_energies)
        step["stage"] = stage
        result.steps.append(step)
        attempt["valid"] = True
        if step["clipping"]:
            result.failure_reason = "clipping"
            return False
        return True
    except (ValueError, RuntimeError) as exc:
        result.failure_reason = f"measurement_failure: {exc}"
        attempt["error"] = result.failure_reason
        return False
    finally:
        attempt["seconds"] = perf_counter() - start
        result.measurement_attempts.append(attempt)


def run_one_shot(waveform: torch.Tensor, sample_rate: int, instruction: str, target: EnergyTarget,
                 config: FeedbackConfig | None = None, generate_fn: GenerateFn | None = None) -> FeedbackResult:
    config = config or FeedbackConfig()
    start = perf_counter()
    _validate_audio(waveform, sample_rate)
    if not instruction.strip():
        raise ValueError("instruction must not be empty")
    energies = absolute_band_energies(waveform, sample_rate)
    prompt = build_user_content(instruction, waveform, sample_rate)
    result = FeedbackResult("one_shot", instruction, asdict(target), _source_id(waveform, sample_rate),
                            asdict(config), prompt, energies)
    result.setup_seconds = perf_counter() - start
    if energies[target.band] <= max(config.min_energy, sum(energies.values()) * config.min_energy_fraction):
        result.failure_reason = "insufficient_target_band_energy"
    elif waveform.abs().max().item() >= config.peak_limit:
        result.failure_reason = "input_clipping"
    else:
        params = _propose(prompt + _task_prompt(target), target, sample_rate, config,
                          generate_fn or generate_from_user_content, result, 0)
        if params is not None:
            _append_measurement(result, waveform, sample_rate, params, target, config, 0)
    if result.steps and result.failure_reason is None and not result.success:
        result.failure_reason = "target_not_reached"
    result.total_seconds = perf_counter() - start
    return result


def run_feedback(waveform: torch.Tensor, sample_rate: int, initial: FeedbackResult,
                 method: Literal["llm_feedback", "deterministic"] = "llm_feedback",
                 generate_fn: GenerateFn | None = None) -> FeedbackResult:
    """Branch from the EXACT One-shot result, with <= max_corrections new DSP calls.

    No best-of-history selection: terminal failures retain their reason and the
    last measured error, even if a previous candidate was better.
    """
    if method not in ("llm_feedback", "deterministic"):
        raise ValueError("unknown feedback method")
    if initial.method != "one_shot" or initial.source_id != _source_id(waveform, sample_rate):
        raise ValueError("Feedback must reuse a one-shot result for the same original audio and rate")
    start = perf_counter()
    result = copy.deepcopy(initial)
    result.method = method
    config, target = FeedbackConfig(**result.config), EnergyTarget(**result.target)
    if result.failure_reason == "target_not_reached":
        result.failure_reason = None
    if result.failure_reason is None and not result.success:
        for stage in range(1, config.max_corrections + 1):
            if method == "llm_feedback":
                params = _propose(build_feedback_prompt(result, target), target, sample_rate, config,
                                  generate_fn or generate_from_user_content, result, stage)
            else:
                params = copy.deepcopy(result.steps[-1]["params"])
                params["gain_db"] = max(-24.0, min(24.0, params["gain_db"] + result.steps[-1]["error_db"]))
            if params is None or not _append_measurement(result, waveform, sample_rate, params, target, config, stage):
                break
            if result.success:
                break
        if result.failure_reason is None and not result.success:
            result.failure_reason = "max_corrections_reached"
    result.total_seconds = initial.total_seconds + perf_counter() - start
    return result
