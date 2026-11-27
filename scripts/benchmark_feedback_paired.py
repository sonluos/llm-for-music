"""Fresh-seed paired 3B one-shot vs DSP feedback, plus budget-matched blind revision."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".tools/matplotlib"))
import numpy as np
import torch
from benchmark_feedback import make_manifest, synthesize
from benchmark_feedback_controlled import load_model
from llm_music.baseline_model import generate_with_model
from llm_music.feedback import EnergyTarget, FeedbackConfig
from llm_music.feedback_controlled import CORNERS, run_controlled
from llm_music.feedback_paired import predict_once, run_blind

METHODS = ("one_shot", "blind_revision", "feedback", "numeric_unit", "numeric_secant")
LABELS = ("3B one-shot", "3B blind revisions", "3B DSP feedback", "Numeric unit", "Numeric secant")
COLORS = ("#4263eb", "#ae3ec9", "#e67700", "#2f9e44", "#087f5b")


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design() -> dict:
    cases = make_manifest(2026110300)
    targets = (-5., -2., 2., 5., -4., 4.)
    for i, case in enumerate(cases):
        case.update(id=f"paired-{i:02d}", target_db=targets[i % 6])
        case["instruction"] = f"원본 기준 {'저역' if case['band'] == 'low' else '고역'}의 절대 에너지를 {abs(case['target_db']):g}dB {'줄여줘' if case['target_db'] < 0 else '높여줘'}."
    files = (Path(__file__), ROOT / "src/llm_music/feedback_paired.py", ROOT / "src/llm_music/feedback_controlled.py",
             ROOT / "src/llm_music/feedback.py", ROOT / "src/llm_music/baseline_model.py",
             ROOT / "scripts/benchmark_feedback.py", ROOT / "scripts/benchmark_feedback_controlled.py")
    return {"cases": cases, "seed": 2026110300, "corners_hz": CORNERS,
            "model": "Qwen/Qwen2.5-3B-Instruct", "model_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
            "initial": "One actual 3B original-features prediction, shared without regeneration",
            "primary": ["one_shot", "feedback"], "secondary": ["blind_revision", "numeric_unit", "numeric_secant"],
            "config": {"max_corrections": 3, "tolerance_db": .5, "max_retries": 1},
            "budget": "Initial + at most 3 additional DSP proposals; one retry per invalid proposal",
            "early_stop": "All conditions use same evaluator tolerance. Blind model receives no measured values/labels.",
            "endpoint": "last measured, not best historical; invalid predictions remain failures",
            "branch_order": "alternate feedback-first/blind-first by case index; numeric branches afterwards",
            "decoding": "greedy, GPU float16, max_new_tokens=96; CPU float64 DSP",
            "sources": {str(p.relative_to(ROOT)): sha(p) for p in files}}


def metrics(results: list[dict]) -> dict:
    errors = [abs(r["final_error_db"]) for r in results if r["final_error_db"] is not None]
    outside = [r["steps"][-1]["off_target_mean_abs_db"] for r in results if r["steps"]]
    reasons = {}
    for r in results:
        if r["failure_reason"]:
            reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
    return {"n": len(results), "coverage": len(errors), "mae_db": float(np.mean(errors)) if errors else None,
            "median_db": float(np.median(errors)) if errors else None, "std_db": float(np.std(errors)) if errors else None,
            "successes": sum(r["success"] for r in results), "success_pct": 100 * sum(r["success"] for r in results) / len(results),
            "seconds": float(np.mean([r["total_seconds"] for r in results])),
            "initial_llm_seconds": float(np.mean([r["initial_inference_seconds"] for r in results])),
            "extra_llm_seconds": float(np.mean([r["feedback_inference_seconds"] for r in results])),
            "corrections": float(np.mean([r["corrections"] for r in results])),
            "generation_attempts": sum(len(r["calls"]) for r in results),
            "invalid_attempts": sum(not c["valid"] for r in results for c in r["calls"]),
            "outside_db": float(np.mean(outside)) if outside else None, "failures": reasons}


def summarize(records: list[dict]) -> dict:
    return {m: metrics([r["results"][m] for r in records]) for m in METHODS}


def export_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from llm_music.apply_effect import apply_predicted_effect
    from llm_music.feedback import BANDS
    from llm_music.baseline_model import extract_json
    plan, records = read(out / "plan.json"), read(out / "results.json")
    assert [r["case"] for r in records] == plan["cases"]
    for path, expected in plan["sources"].items():
        assert sha(ROOT / path) == expected, path
    rows, traces = [], []
    checked, initial_calls, corrections = 0, 0, 0
    for record in records:
        case, results = record["case"], record["results"]
        initial = results["one_shot"]
        x, sr = synthesize(case), case["sample_rate"]
        def energy(w):
            f = np.fft.rfftfreq(w.numel(), 1 / sr)
            lo, hi = BANDS[case["band"]]
            return 2 / w.numel()**2 * np.square(np.abs(np.fft.rfft(w.numpy()))[(f >= lo) & (f < hi)]).sum()
        before = energy(x)
        initial_calls += len(initial["calls"])
        for method, result in results.items():
            assert result["steps"][:1] == initial["steps"][:1]
            assert result["calls"][:len(initial["calls"])] == initial["calls"]
            assert result["corrections"] <= 3
            assert result["final_error_db"] == (result["steps"][-1]["error_db"] if result["steps"] else None)
            for step in result["steps"]:
                assert step["params"]["freq_hz"] == CORNERS[case["band"]]
                y = apply_predicted_effect(x, sr, step["params"])
                delta = 10 * np.log10(energy(y) / before)
                assert abs(delta - step["delta_db"]) < 1e-7
                assert abs(case["target_db"] - delta - step["error_db"]) < 1e-7
                checked += 1
                traces.append({"case": case["id"], "method": method, "stage": step["stage"],
                               "gain_db": step["params"]["gain_db"], "delta_db": step["delta_db"],
                               "error_db": step["error_db"], "peak": step["peak"]})
            for call in result["calls"]:
                if call["stage"] == 0:
                    assert "Original audio features" in call["prompt"]
                    assert "No processed-audio measurements are available" in call["prompt"]
                else:
                    corrections += 1
                    previous = result["steps"][call["stage"] - 1]
                    if method == "feedback":
                        assert f"Actual measured change: {previous['delta_db']:.3f}" in call["prompt"]
                        assert f"Error (target minus actual): {previous['error_db']:.3f}" in call["prompt"]
                    if method == "blind_revision":
                        assert "Actual measured change: unavailable" in call["prompt"]
                        assert "Error (target minus actual): unavailable" in call["prompt"]
                        assert "measured_db" not in call["prompt"].split("\nInvalid JSON/parameters:")[0]
                if call["valid"]:
                    attempt = next(a for a in result["measurement_attempts"] if a["stage"] == call["stage"])
                    assert extract_json(call["raw"]) == attempt["params"]
            rows.append({"case": case["id"], "profile": case["profile"], "band": case["band"], "target_db": case["target_db"],
                         "method": method, "initial_gain_db": initial["steps"][0]["params"]["gain_db"] if initial["steps"] else None,
                         "final_error_db": result["final_error_db"], "success": result["success"],
                         "failure": result["failure_reason"], "corrections": result["corrections"], "seconds": result["total_seconds"]})
    summary = summarize(records)
    write(out / "summary.json", summary)
    export_csv(out / "cases.csv", rows)
    export_csv(out / "traces.csv", traces)
    export_csv(out / "summary.csv", [{"method": m, **{k: v for k, v in s.items() if not isinstance(v, dict)}} for m, s in summary.items()])
    comparisons = {}
    rng = np.random.default_rng(20261104)
    for reference in ("one_shot", "blind_revision"):
        paired = [r for r in records if r["results"][reference]["final_error_db"] is not None and
                  r["results"]["feedback"]["final_error_db"] is not None]
        differences = np.array([abs(r["results"][reference]["final_error_db"]) - abs(r["results"]["feedback"]["final_error_db"]) for r in paired])
        clusters = np.array([np.mean([d for r, d in zip(paired, differences) if r["case"]["profile"] == profile])
                             for profile in sorted({r["case"]["profile"] for r in paired})])
        boot = rng.choice(clusters, size=(10000, len(clusters)), replace=True).mean(axis=1) if len(clusters) else np.array([])
        comparisons[reference] = {"paired_n": len(paired), "mean_error_reduction_db": float(np.mean(differences)) if len(differences) else None,
                                  "improved": int((differences > .001).sum()), "worsened": int((differences < -.001).sum()),
                                  "exploratory_profile_bootstrap_95pct": np.quantile(boot, [.025, .975]).tolist() if len(boot) else None}
    write(out / "audit.json", {"numpy_checks": checked, "actual_initial_calls": initial_calls,
                              "corrective_calls": corrections, "identical_initials": True,
                              "raw_matches_applied": True, "comparisons": comparisons})
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, ylabel in ((axes[0], "mae_db", "Mean absolute target error (dB)"),
                               (axes[1], "success_pct", "Success rate (%)")):
        values = [summary[m][metric] if summary[m][metric] is not None else np.nan for m in METHODS]
        ax.bar(range(len(METHODS)), values, color=COLORS)
        ax.set(xticks=range(len(METHODS)), xticklabels=LABELS, ylabel=ylabel)
        ax.tick_params(axis="x", labelrotation=25)
        for i, value in enumerate(values):
            if np.isfinite(value):
                ax.text(i, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"Same actual 3B initialization, N={len(records)}, tolerance +/-0.5 dB")
    fig.tight_layout()
    fig.savefig(figures / "paired_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, method in zip(axes, ("blind_revision", "feedback")):
        for record in records:
            steps = record["results"][method]["steps"]
            ax.plot([s["stage"] for s in steps], [abs(s["error_db"]) for s in steps], ".-", alpha=.35)
        ax.axhline(.5, color="black", linestyle="--")
        ax.set(title=method, xlabel="Correction index (0 = shared 3B prediction)", ylabel="Absolute target error (dB)", xticks=range(4))
    fig.tight_layout()
    fig.savefig(figures / "paired_trajectories.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"summary": summary, "comparisons": comparisons}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("prepare", "run", "analyze"))
    parser.add_argument("--root", type=Path, default=Path("data/feedback/paired_3b"))
    args = parser.parse_args()
    out = args.root
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    if args.phase == "prepare":
        if (out / "plan.json").exists():
            raise FileExistsError(out / "plan.json")
        write(out / "plan.json", design())
        print("Fixed 36 fresh cases before inference; initial prediction is an actual 3B call.")
        return
    if args.phase == "analyze":
        analyze(out)
        return
    plan = read(out / "plan.json")
    for path, expected in plan["sources"].items():
        assert sha(ROOT / path) == expected, path
    if (out / "results.json").exists():
        raise FileExistsError("Use a new root; do not overwrite existing outputs")
    model, tokenizer, metadata = load_model(plan["model"], "cuda")
    assert metadata["revision"] == plan["model_revision"]
    write(out / "model.json", metadata)
    def generate(prompt: str) -> str:
        raw = generate_with_model(prompt, model, tokenizer, max_new_tokens=96)
        torch.cuda.synchronize()
        return raw
    records = []
    start = perf_counter()
    for index, case in enumerate(plan["cases"]):
        x, sr = synthesize(case), case["sample_rate"]
        initial = predict_once(x, sr, case["instruction"], EnergyTarget(case["band"], case["target_db"]), generate,
                               FeedbackConfig(**plan["config"]))
        results = {"one_shot": initial.to_dict()}
        for method in (("feedback", "blind_revision") if index % 2 == 0 else ("blind_revision", "feedback")):
            result = run_controlled(x, sr, initial, "llm", generate, "compact") if method == "feedback" else run_blind(x, sr, initial, generate)
            result.method = method
            results[method] = result.to_dict()
        for method in ("numeric_unit", "numeric_secant"):
            results[method] = run_controlled(x, sr, initial, method).to_dict()
        records.append({"case": case, "results": results})
        write(out / "results.json", records)
        write(out / "summary.json", summarize(records))
        print(f"[{index+1}/36] " + json.dumps({m: {"error": r["final_error_db"], "success": r["success"], "extra": r["corrections"]} for m, r in results.items()}), flush=True)
    write(out / "runtime.json", {"wall_seconds": perf_counter() - start, "plan_sha256": sha(out / "plan.json")})
    analyze(out)


if __name__ == "__main__":
    main()
