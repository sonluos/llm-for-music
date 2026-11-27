"""Export and independently audit the completed locked gain-control study."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import benchmark_feedback_controlled as study
import matplotlib.pyplot as plt
import numpy as np
from llm_music.apply_effect import apply_predicted_effect
from llm_music.baseline_model import extract_json
from llm_music.feedback import BANDS
from llm_music.feedback_controlled import CORNERS

LABELS = {"one_shot": "Naive initial", "numeric_unit": "Numeric unit", "numeric_secant": "Numeric secant",
          "small_long": "0.5B long", "small_compact": "0.5B compact", "large_compact": "3B compact"}
COLORS = ("#868e96", "#2f9e44", "#087f5b", "#4263eb", "#748ffc", "#e67700")


def energy(x: np.ndarray, sample_rate: int, band: str) -> float:
    frequencies = np.fft.rfftfreq(len(x), 1 / sample_rate)
    low, high = BANDS[band]
    return float(2 / len(x)**2 * np.sum(np.abs(np.fft.rfft(x))[(frequencies >= low) & (frequencies < high)]**2))


def export_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root: Path) -> dict:
    plan = study.read(root / "study-plan.json")
    freeze = study.read(root / "freeze.json")
    assert freeze["plan_sha256"] == study.digest(root / "study-plan.json")
    for relative, expected in plan["sources"].items():
        assert study.digest(ROOT / relative) == expected, relative
    dev_seeds = {c["noise_seed"] for c in plan["development"]}
    test_seeds = {c["noise_seed"] for c in plan["heldout"]}
    assert not dev_seeds & test_seeds
    assert not {c["target_db"] for c in plan["development"]} & {c["target_db"] for c in plan["heldout"]}
    all_groups = {}
    rows, traces, checked_steps, feedback_calls = [], [], 0, 0
    directions = {}
    hashes = {"development": set(), "heldout": set()}
    for split in ("development", "heldout"):
        groups = study.read(root / split / "baselines.json")
        groups.update({v: study.read(root / split / f"{v}.json") for v in study.VARIANTS})
        n = len(plan[split])
        assert all(len(v) == n for v in groups.values())
        assert all([r["case"] for r in records] == plan[split] for records in groups.values())
        originals = groups["one_shot"]
        for method, records in groups.items():
            directions[f"{split}/{method}"] = {"toward": 0, "away": 0, "stationary": 0}
            for original, row in zip(originals, records):
                case, result = row["case"], row["result"]
                assert result["steps"][0] == original["result"]["steps"][0]
                assert result["steps"][0]["params"]["gain_db"] == case["target_db"]
                assert result["corrections"] <= 3
                assert result["final_error_db"] == result["steps"][-1]["error_db"]
                assert result["success"] == (result["failure_reason"] is None and abs(result["final_error_db"]) <= .5)
                hashes[split].add(result["source_id"])
                x = study.synthesize(case)
                before = energy(x.numpy(), case["sample_rate"], case["band"])
                for step in result["steps"]:
                    assert step["params"]["freq_hz"] == CORNERS[case["band"]]
                    y = apply_predicted_effect(x, case["sample_rate"], step["params"])
                    measured = 10 * math.log10(energy(y.numpy(), case["sample_rate"], case["band"]) / before)
                    assert abs(measured - step["delta_db"]) < 1e-7
                    assert abs(case["target_db"] - measured - step["error_db"]) < 1e-7
                    checked_steps += 1
                    if step["stage"] > 0:
                        previous = result["steps"][step["stage"] - 1]
                        gain_move = step["params"]["gain_db"] - previous["params"]["gain_db"]
                        category = "stationary" if abs(gain_move) < .001 else (
                            "toward" if gain_move * previous["error_db"] > 0 else "away")
                        directions[f"{split}/{method}"][category] += 1
                    traces.append({"split": split, "method": method, "case": case["id"], "stage": step["stage"],
                                   "gain_db": step["params"]["gain_db"], "delta_db": step["delta_db"],
                                   "error_db": step["error_db"], "peak": step["peak"],
                                   "low_change_db": step["band_changes_db"]["low"],
                                   "mid_change_db": step["band_changes_db"]["mid"],
                                   "high_change_db": step["band_changes_db"]["high"]})
                for call in result["calls"]:
                    previous = result["steps"][call["stage"] - 1]
                    if method.endswith("compact"):
                        assert f"Current gain: {previous['params']['gain_db']:.3f}" in call["prompt"]
                        assert f"Actual measured change: {previous['delta_db']:.3f}" in call["prompt"]
                        assert f"Error (target minus actual): {previous['error_db']:.3f}" in call["prompt"]
                    else:
                        payload = call["prompt"].split("DSP feedback (measured, not an estimate):\n")[1].split("\nPropose")[0]
                        feedback = json.loads(payload)
                        assert feedback["current_params"] == previous["params"]
                        assert feedback["measured_delta_db"] == previous["delta_db"]
                        assert feedback["error_db"] == previous["error_db"]
                    feedback_calls += 1
                    if call["valid"]:
                        attempt = next(a for a in result["measurement_attempts"] if a["stage"] == call["stage"])
                        assert extract_json(call["raw"]) == attempt["params"]
                rows.append({"split": split, "method": method, "case": case["id"], "band": case["band"],
                             "target_db": case["target_db"], "error_db": result["final_error_db"],
                             "success": result["success"], "failure": result["failure_reason"],
                             "corrections": result["corrections"], "seconds": result["total_seconds"],
                             "outside_db": result["steps"][-1]["off_target_mean_abs_db"]})
        all_groups[split] = groups
    assert not hashes["development"] & hashes["heldout"]
    assert len(hashes["development"]) == 12 and len(hashes["heldout"]) == 36
    summary = {split: {m: study.metrics(records) for m, records in groups.items()} for split, groups in all_groups.items()}
    band_summary = {split: {band: {m: study.metrics([r for r in records if r["case"]["band"] == band])
                                  for m, records in groups.items()} for band in ("low", "high")}
                    for split, groups in all_groups.items()}
    for variant in study.VARIANTS:
        development_metadata = study.read(root / "development" / f"{variant}-metadata.json")
        heldout_metadata = study.read(root / "heldout" / f"{variant}-metadata.json")
        for key in ("name", "revision", "device", "dtype", "torch", "gpu"):
            assert development_metadata[key] == heldout_metadata[key]
    primary = freeze["selected"]
    reference = np.array([abs(r["result"]["final_error_db"]) for r in all_groups["heldout"]["one_shot"]])
    selected = np.array([abs(r["result"]["final_error_db"]) for r in all_groups["heldout"][primary]])
    differences = reference - selected
    rng = np.random.default_rng(20261120)
    bootstrap = rng.choice(differences, size=(10000, len(differences)), replace=True).mean(axis=1)
    profiles = sorted({r["case"]["profile"] for r in all_groups["heldout"][primary]})
    cluster_means = np.array([np.mean([difference for row, difference in zip(all_groups["heldout"][primary], differences)
                                     if row["case"]["profile"] == profile]) for profile in profiles])
    cluster_bootstrap = rng.choice(cluster_means, size=(10000, len(profiles)), replace=True).mean(axis=1)
    first_errors, first_successes = [], 0
    for row in all_groups["heldout"][primary]:
        steps = row["result"]["steps"]
        prefix = steps[min(1, len(steps) - 1)]
        first_errors.append(abs(prefix["error_db"]))
        first_successes += abs(prefix["error_db"]) <= .5 and not prefix["clipping"]
    audit = {"source_hashes_match": True, "plan_freeze_hash_matches": True,
             "disjoint_targets_and_noise_seeds": True, "disjoint_audio_hashes": True,
             "numpy_fft_checks": checked_steps, "feedback_calls": feedback_calls,
             "primary_selected_on_development": primary,
             "paired_mae_reduction_db": float(differences.mean()),
             "exploratory_case_bootstrap_95pct": np.quantile(bootstrap, [.025, .975]).tolist(),
             "exploratory_profile_cluster_bootstrap_95pct": np.quantile(cluster_bootstrap, [.025, .975]).tolist(),
             "same_model_single_correction_posthoc": {
                 "mae_db": float(np.mean(first_errors)), "successes": int(first_successes),
                 "n": len(first_errors), "description": "Trajectory prefix with at most one valid correction; includes the initial DSP measurement. Not a no-feedback LLM baseline."},
             "heldout_improved_cases": int((differences > .001).sum()),
             "heldout_worsened_cases": int((differences < -.001).sum())}
    study.write(root / "summary.json", summary)
    study.write(root / "band-summary.json", band_summary)
    study.write(root / "direction-analysis.json", {"posthoc_diagnostic": True, "stationary_threshold_gain_db": .001,
                                                  "directions": directions})
    study.write(root / "audit.json", audit)
    export_csv(root / "cases.csv", rows)
    export_csv(root / "traces.csv", traces)
    export_csv(root / "summary.csv", [{"split": split, "method": m, **s} for split, group in summary.items() for m, s in group.items()])
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    methods = list(LABELS)
    for split, n in (("development", 12), ("heldout", 36)):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for ax, key, ylabel in ((axes[0], "mae_db", "Mean absolute target error (dB)"),
                                (axes[1], "success_pct", "Success rate (%)")):
            values = [summary[split][m][key] for m in methods]
            ax.bar(range(6), values, color=COLORS)
            ax.set(xticks=range(6), xticklabels=[LABELS[m] for m in methods], ylabel=ylabel)
            ax.tick_params(axis="x", labelrotation=35)
            for i, value in enumerate(values):
                ax.text(i, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        fig.suptitle(f"{split}: N={n}, fixed corners, naive initial gain=target; tolerance +/-0.5 dB")
        fig.tight_layout()
        fig.savefig(figures / f"{split}_comparison.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(reference, selected, color="#e67700")
    limit = max(reference.max(), selected.max()) * 1.05
    ax.plot([0, limit], [0, limit], "--", color="gray", label="equal error")
    ax.set(xlabel="Naive initial error (dB)", ylabel=f"Selected {LABELS[primary]} error (dB)", title="Paired held-out cases; lower than diagonal = improved")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "heldout_paired_errors.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for family, ax in zip(study.make_manifest(0)[::6], axes.flat):
        profile = family["profile"]
        for row in all_groups["heldout"][primary]:
            if row["case"]["profile"] != profile:
                continue
            steps = row["result"]["steps"]
            ax.plot([s["stage"] for s in steps], [abs(s["error_db"]) for s in steps], ".-", alpha=.8,
                    label=f"{row['case']['band']} {row['case']['target_db']:+g}")
        ax.axhline(.5, color="gray", linestyle="--")
        ax.set(title=profile, xlabel="Correction index (0=initial)", ylabel="Absolute error (dB)", xticks=range(4))
        ax.legend(fontsize=7)
    fig.suptitle(f"Frozen {LABELS[primary]} feedback: every held-out case, grouped by signal profile")
    fig.tight_layout()
    fig.savefig(figures / "heldout_trajectories.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for family, ax in zip(study.make_manifest(0)[::6], axes.flat):
        for row in all_groups["heldout"][primary]:
            if row["case"]["profile"] == family["profile"]:
                steps = row["result"]["steps"]
                ax.plot([s["stage"] for s in steps], [s["params"]["gain_db"] for s in steps], ".-",
                        label=f"{row['case']['band']} {row['case']['target_db']:+g}")
        ax.set(title=family["profile"], xlabel="Correction index (0=initial)", ylabel="EQ gain (dB)", xticks=range(4))
        ax.legend(fontsize=7)
    fig.suptitle(f"Actual LLM-generated gains: frozen {LABELS[primary]}")
    fig.tight_layout()
    fig.savefig(figures / "heldout_gain_trajectories.png", dpi=180)
    plt.close(fig)
    budget_rows = [
        {"condition": "Naive initial", "mae_db": summary["heldout"]["one_shot"]["mae_db"],
         "success_pct": summary["heldout"]["one_shot"]["success_pct"]},
        {"condition": "3B: at most 1 correction", "mae_db": float(np.mean(first_errors)),
         "success_pct": 100 * first_successes / len(first_errors)},
        {"condition": "3B: at most 3 corrections", "mae_db": summary["heldout"][primary]["mae_db"],
         "success_pct": summary["heldout"][primary]["success_pct"]},
    ]
    export_csv(root / "iteration-budget-posthoc.csv", budget_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, ylabel in ((axes[0], "mae_db", "Mean absolute error (dB)"),
                            (axes[1], "success_pct", "Success rate (%)")):
        values = [r[key] for r in budget_rows]
        ax.bar(range(3), values, color=("#868e96", "#f59f00", "#e67700"))
        ax.set(xticks=range(3), xticklabels=[r["condition"] for r in budget_rows], ylabel=ylabel)
        ax.tick_params(axis="x", labelrotation=15)
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.2f}", ha="center", va="bottom")
    fig.suptitle("Secondary trajectory-prefix analysis, N=36; includes initial DSP measurement")
    fig.tight_layout()
    fig.savefig(figures / "same_model_iteration_budget.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {"summary": summary, "audit": audit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/feedback/controlled_study"))
    result = analyze(parser.parse_args().root)
    print(json.dumps(result, indent=2))
