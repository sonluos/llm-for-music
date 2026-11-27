"""Paired actual-Qwen EQ energy experiment. No training, target EQ gains or fallback.

Manifest is saved BEFORE inference. All three branches share exactly the same
initial prediction and measurement. Run --smoke for six preregistered cases,
then the full 36-case experiment to a different output directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".tools" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from llm_music.apply_effect import apply_predicted_effect
from llm_music.baseline_model import MODEL_NAME, SYSTEM_PROMPT, generate_with_model, get_model_and_tokenizer
from llm_music.feedback import BANDS, EnergyTarget, FeedbackConfig, run_feedback, run_one_shot

METHODS = ("one_shot", "llm_feedback", "deterministic")
COLORS = ("#4263eb", "#e67700", "#099268")
TASKS = (("low", -3.), ("low", -6.), ("low", 3.), ("low", 6.), ("high", -3.), ("high", 3.))
PROFILES = (
    ("bass", (60, 150, 225, 700, 1600, 5500, 10000), (.22, .16, .10, .06, .04, .02, .015)),
    ("mid", (70, 160, 220, 700, 1600, 5500, 10000), (.035, .025, .02, .20, .14, .04, .02)),
    ("treble", (80, 170, 230, 800, 2000, 7000, 13000), (.02, .02, .015, .04, .04, .14, .12)),
    ("balanced", (60, 155, 235, 900, 2800, 6000, 12000), (.10, .08, .06, .10, .08, .09, .07)),
    ("low_edge", (185, 225, 245, 1200, 3000, 6000, 12000), (.12, .12, .12, .05, .04, .04, .03)),
    ("high_edge", (85, 160, 500, 2000, 4050, 4500, 5200), (.05, .04, .05, .06, .14, .12, .10)),
)


def make_manifest(seed: int = 20261102) -> list[dict[str, Any]]:
    """36 fixed cases: 6 spectral families x 6 targets; each waveform is distinct."""
    cases = []
    for profile_index, (name, freqs, amps) in enumerate(PROFILES):
        for task_index, (band, target_db) in enumerate(TASKS):
            index = profile_index * len(TASKS) + task_index
            rng = np.random.default_rng(seed + index)
            verb = "줄여줘" if target_db < 0 else "높여줘"
            instruction = f"{'저음' if band == 'low' else '고음'}을 {abs(target_db):g}dB {verb}."
            cases.append({"id": f"case-{index:02d}", "profile": name, "sample_rate": 44100,
                          "duration_seconds": 1.0 + .25 * (profile_index % 3),
                          "frequencies_hz": (np.array(freqs) * rng.uniform(.995, 1.005, len(freqs))).tolist(),
                          "amplitudes": (np.array(amps) * rng.uniform(.9, 1.1, len(amps))).tolist(),
                          "phases_rad": rng.uniform(0, 2 * np.pi, len(freqs)).tolist(),
                          "noise_std": .0015, "noise_seed": seed + 10000 + index,
                          "source_scale": .35, "band": band, "target_db": target_db,
                          "instruction": instruction,
                          "smoke": task_index == profile_index})
    return cases


def synthesize(case: dict[str, Any]) -> torch.Tensor:
    generator = torch.Generator().manual_seed(case["noise_seed"])
    t = torch.arange(round(case["sample_rate"] * case["duration_seconds"]), dtype=torch.float64) / case["sample_rate"]
    audio = sum(a * torch.sin(2 * math.pi * f * t + phase)
                for a, f, phase in zip(case["amplitudes"], case["frequencies_hz"], case["phases_rad"]))
    # Fixed synthesis scale, NOT per-candidate or output normalization.
    audio *= case["source_scale"] / sum(case["amplitudes"])
    audio += torch.randn(t.shape, generator=generator, dtype=torch.float64) * case["noise_std"]
    return audio


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for method in METHODS:
        rows = [r["results"][method] for r in records]
        errors = [abs(r["final_error_db"]) for r in rows if r["final_error_db"] is not None]
        reasons: dict[str, int] = {}
        for row in rows:
            if row["failure_reason"]:
                reasons[row["failure_reason"]] = reasons.get(row["failure_reason"], 0) + 1
        paired = [(abs(r["results"]["one_shot"]["final_error_db"]), abs(r["results"][method]["final_error_db"]))
                  for r in records if r["results"]["one_shot"]["final_error_db"] is not None and
                  r["results"][method]["final_error_db"] is not None]
        mean = lambda key: float(np.mean([r[key] for r in rows]))
        outside = [s["off_target_mean_abs_db"] for r in rows for s in r["steps"][-1:]]
        summary[method] = {
            "cases": len(rows), "measured_endpoints": len(errors),
            "mae_db": float(np.mean(errors)) if errors else None,
            "median_abs_error_db": float(np.median(errors)) if errors else None,
            "std_abs_error_db": float(np.std(errors)) if errors else None,
            "success_rate_pct": 100 * sum(r["success"] for r in rows) / len(rows),
            "failure_rate_pct": 100 * sum(not r["success"] for r in rows) / len(rows),
            "mean_corrections": mean("corrections"), "mean_total_seconds": mean("total_seconds"),
            "mean_initial_inference_seconds": mean("initial_inference_seconds"),
            "mean_feedback_inference_seconds": mean("feedback_inference_seconds"),
            "mean_dsp_measurement_seconds": mean("dsp_measurement_seconds"),
            "mean_dsp_evaluations": mean("dsp_evaluations"),
            "invalid_generation_attempts": sum(not c["valid"] for r in rows for c in r["calls"]),
            "off_target_mean_abs_db": float(np.mean(outside)) if outside else None,
            "paired_cases": len(paired), "improved_cases": sum(b < a - 1e-6 for a, b in paired),
            "worsened_cases": sum(b > a + 1e-6 for a, b in paired),
            "unchanged_cases": sum(abs(b - a) <= 1e-6 for a, b in paired),
            "failure_reasons": reasons,
            "success_sensitivity_pct": {str(tol): 100 * sum(
                r["final_error_db"] is not None and abs(r["final_error_db"]) <= tol and
                r["failure_reason"] in (None, "target_not_reached", "max_corrections_reached") and
                not r["steps"][-1]["clipping"] for r in rows) / len(rows) for tol in (.25, .5, 1.)},
        }
    return summary


def save_tables(out: Path, records: list[dict[str, Any]]) -> None:
    cases, traces = [], []
    for record in records:
        case = record["case"]
        for method, result in record["results"].items():
            row = {"case_id": case["id"], "profile": case["profile"], "band": case["band"],
                   "target_db": case["target_db"], "method": method}
            row.update({k: result[k] for k in ("final_error_db", "success", "failure_reason", "corrections",
                        "total_seconds", "initial_inference_seconds", "feedback_inference_seconds",
                        "dsp_measurement_seconds", "generation_attempts", "dsp_evaluations")})
            row["abs_error_db"] = abs(result["final_error_db"]) if result["final_error_db"] is not None else None
            cases.append(row)
            for step in result["steps"]:
                traces.append({"case_id": case["id"], "method": method, "stage": step["stage"],
                               "target_db": case["target_db"], "delta_db": step["delta_db"],
                               "error_db": step["error_db"], "gain_db": step["params"]["gain_db"],
                               "freq_hz": step["params"]["freq_hz"], "peak": step["peak"],
                               "clipping": step["clipping"], **{f"{k}_change_db": v for k, v in step["band_changes_db"].items()}})
    _write_csv(out / "cases.csv", cases)
    _write_csv(out / "traces.csv", traces)
    summary = summarize(records)
    _write_json(out / "summary.json", summary)
    _write_csv(out / "summary.csv", [{"method": m, **{k: v for k, v in s.items() if not isinstance(v, dict)}}
                                     for m, s in summary.items()])


def plot_results(out: Path, records: list[dict[str, Any]]) -> None:
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    summary = summarize(records)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    def save(name):
        plt.tight_layout()
        plt.savefig(figures / name, dpi=180, bbox_inches="tight")
        plt.close()
    n = len(records)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (method, color) in enumerate(zip(METHODS, COLORS)):
        errors = [abs(r["results"][method]["final_error_db"]) for r in records if r["results"][method]["final_error_db"] is not None]
        if errors:
            ax.bar(i, np.mean(errors), yerr=np.std(errors), color=color, alpha=.55, capsize=5)
            ax.scatter(i + np.linspace(-.14, .14, len(errors)), errors, color=color, s=14)
    ax.axhline(.5, color="gray", linestyle="--", label="0.5 dB tolerance")
    ax.set(xticks=range(3), xticklabels=METHODS, ylabel="Absolute target error (dB)",
           title=f"Measured endpoint errors; N={n}, bars=mean +/- population SD")
    ax.legend()
    save("error_comparison.png")

    for metric, ylabel, filename in (("error_db", "Absolute target error (dB)", "error_trajectories.png"),
                                     ("gain_db", "EQ gain (dB)", "gain_trajectories.png")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
        for ax, method, color in zip(axes, METHODS[1:], COLORS[1:]):
            for record in records:
                steps = record["results"][method]["steps"]
                ys = [abs(s[metric]) if metric == "error_db" else s["params"][metric] for s in steps]
                ax.plot([s["stage"] for s in steps], ys, ".-", color=color, alpha=.4, linewidth=.9)
            if metric == "error_db":
                ax.axhline(.5, color="black", linestyle="--", linewidth=1)
            ax.set(title=method, xlabel="Correction index (0 = shared initial)", ylabel=ylabel,
                   xticks=range(4))
        fig.suptitle(f"Every case trajectory (no best-step selection); N={n}")
        save(filename)

    values = np.array([[abs(r["results"][m]["final_error_db"]) if r["results"][m]["final_error_db"] is not None else np.nan
                        for m in METHODS] for r in records])
    fig, ax = plt.subplots(figsize=(7, max(4, n * .23)))
    image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap="YlOrRd", vmin=0)
    ax.set(xticks=range(3), xticklabels=METHODS, yticks=range(n),
           yticklabels=[r["case"]["id"] for r in records], title="All case endpoint errors (gray = no measurement)")
    ax.set_facecolor("lightgray")
    fig.colorbar(image, ax=ax, label="Absolute target error (dB)")
    save("case_errors.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, ylabel in zip(axes, ("success_rate_pct", "mean_total_seconds"), ("Success rate (%)", "Mean seconds / case")):
        ax.bar(METHODS, [summary[m][key] for m in METHODS], color=COLORS)
        ax.set(ylabel=ylabel, title="Tolerance +/-0.5 dB" if key.startswith("success") else "Includes shared initial cost in each branch")
        ax.tick_params(axis="x", labelrotation=15)
    save("success_time.png")

    # Descriptive examples chosen by a fixed rule, not removed from aggregate results.
    chosen = []
    for predicate in (lambda r: r["results"]["llm_feedback"]["success"],
                      lambda r: not r["results"]["llm_feedback"]["success"]):
        match = next((r for r in records if predicate(r)), None)
        if match is not None:
            chosen.append(match)
    if not chosen:
        chosen = records[:1]
    fig, axes = plt.subplots(len(chosen), 1, figsize=(10, 3.5 * len(chosen)), squeeze=False)
    fig2, response_axes = plt.subplots(len(chosen), 1, figsize=(10, 3.5 * len(chosen)), squeeze=False)
    for record, ax, response_ax in zip(chosen, axes[:, 0], response_axes[:, 0]):
        case = record["case"]
        x, sr = synthesize(case), case["sample_rate"]
        def spectrum(w):
            return torch.fft.rfftfreq(w.numel(), 1 / sr).numpy(), (20 * torch.log10((2 * torch.fft.rfft(w).abs() / w.numel()).clamp_min(1e-8))).numpy()
        f, db = spectrum(x)
        ax.semilogx(f[1:], db[1:], color="gray", label="original", alpha=.7)
        for method, color in zip(METHODS, COLORS):
            steps = record["results"][method]["steps"]
            if not steps:
                continue
            params = steps[-1]["params"]
            y = apply_predicted_effect(x, sr, params)
            f, db = spectrum(y)
            ax.semilogx(f[1:], db[1:], color=color, linewidth=.8, alpha=.8, label=method)
            impulse = torch.zeros(16384, dtype=torch.float64)
            impulse[0] = 1
            response = torch.fft.rfft(apply_predicted_effect(impulse, sr, params)).abs().clamp_min(1e-8)
            ff = torch.fft.rfftfreq(impulse.numel(), 1 / sr)
            response_ax.semilogx(ff[1:], 20 * response[1:].log10(), color=color, label=method)
        description = f"{case['id']} ({case['profile']}), {case['band']} target {case['target_db']:+g} dB; last measured candidate"
        for a in (ax, response_ax):
            a.set(xlim=(20, 20000), xlabel="Frequency (Hz)", title=description)
            a.legend(fontsize=8)
        ax.set(ylabel="FFT amplitude (dBFS peak)", ylim=(-100, 0))
        response_ax.set(ylabel="EQ response (dB)")
    fig.tight_layout()
    fig.savefig(figures / "spectra.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig2.tight_layout()
    fig2.savefig(figures / "eq_responses.png", dpi=180, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/feedback/experiment"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--max-corrections", type=int, default=3)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    out = args.output
    if args.plots_only:
        plot_results(out, json.loads((out / "results.json").read_text(encoding="utf-8")))
        return
    if (out / "manifest.json").exists():
        raise FileExistsError("Use a new output directory to preserve the previous experiment")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    config = FeedbackConfig(max_corrections=args.max_corrections, max_retries=args.max_retries)
    all_cases = make_manifest(args.seed)
    cases = [c for c in all_cases if c["smoke"]] if args.smoke else all_cases
    out.mkdir(parents=True, exist_ok=True)
    (out / "audio").mkdir(exist_ok=True)
    manifest = {"seed": args.seed, "cases": cases, "all_case_count": len(all_cases),
                "config": asdict(config), "bands_hz": BANDS,
                "measurement": "Rectangular full-record one-sided FFT band mean square; 2/N^2; no output normalization",
                "paired_initial": True, "endpoint_policy": "last measured; never best historical",
                "deterministic_rule": "gain_new=clip(gain+error,-24,24), fixed initial frequency",
                "system_prompt": SYSTEM_PROMPT, "max_new_tokens": 128, "decoding": "greedy",
                "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  (Path(__file__), Path(__file__).parents[1] / "src/llm_music/feedback.py",
                                   Path(__file__).parents[1] / "src/llm_music/baseline_model.py")}}
    _write_json(out / "manifest.json", manifest)  # must precede any model inference
    start = perf_counter()
    model, tokenizer = get_model_and_tokenizer()
    load_seconds = perf_counter() - start
    generate = lambda prompt: generate_with_model(prompt, model, tokenizer, max_new_tokens=128)
    records = []
    started = perf_counter()
    for index, case in enumerate(cases):
        x, sr = synthesize(case), case["sample_rate"]
        target = EnergyTarget(case["band"], case["target_db"])
        initial = run_one_shot(x, sr, case["instruction"], target, config, generate)
        loop = run_feedback(x, sr, initial, "llm_feedback", generate)
        deterministic = run_feedback(x, sr, initial, "deterministic")
        results = {r.method: r.to_dict() for r in (initial, loop, deterministic)}
        record = {"case": case, "results": results}
        records.append(record)
        sf.write(out / "audio" / f"{case['id']}-original.wav", x.numpy(), sr, subtype="FLOAT")
        for method, result in results.items():
            if result["steps"]:
                y = apply_predicted_effect(x, sr, result["steps"][-1]["params"])
                sf.write(out / "audio" / f"{case['id']}-{method}-last-measured.wav", y.numpy(), sr, subtype="FLOAT")
        _write_json(out / "results.json", records)
        save_tables(out, records)
        printable = {m: {"error_db": r["final_error_db"], "success": r["success"],
                         "corrections": r["corrections"], "failure": r["failure_reason"]} for m, r in results.items()}
        print(f"[{index+1}/{len(cases)}] {case['id']} " + json.dumps(printable), flush=True)
    import transformers
    metadata = {"utc_time": datetime.now(timezone.utc).isoformat(), "model": MODEL_NAME,
                "model_revision": getattr(model.config, "_commit_hash", None),
                "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "device": str(next(model.parameters()).device), "threads": torch.get_num_threads(),
                "model_load_seconds": load_seconds, "experiment_wall_seconds": perf_counter() - started,
                "manifest_sha256": hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()}
    _write_json(out / "metadata.json", metadata)
    plot_results(out, records)
    print(json.dumps(summarize(records), indent=2), flush=True)


if __name__ == "__main__":
    main()
