"""Sequential development and locked held-out study for gain-only DSP feedback."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".tools/matplotlib"))
import numpy as np
import torch
from benchmark_feedback import make_manifest, synthesize
from llm_music.baseline_model import disable_sampling_generation_defaults, generate_with_model
from llm_music.feedback import EnergyTarget, FeedbackConfig, FeedbackResult
from llm_music.feedback_controlled import CORNERS, DeviceTokenizer, controlled_initial, run_controlled

VARIANTS = {
    "small_long": ("Qwen/Qwen2.5-0.5B-Instruct", "long"),
    "small_compact": ("Qwen/Qwen2.5-0.5B-Instruct", "compact"),
    "large_compact": ("Qwen/Qwen2.5-3B-Instruct", "compact"),
}


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design() -> dict:
    dev = make_manifest(20261103)
    chosen = []
    for family in range(6):
        for offset, band, target in ((0, "low", -3.), (5, "high", 3.)) if family % 2 == 0 else ((2, "low", 3.), (4, "high", -3.)):
            case = dev[family * 6 + offset]
            case.update(id=f"dev-{len(chosen):02d}", band=band, target_db=target)
            case["instruction"] = f"{'저음' if band == 'low' else '고음'}을 3dB {'줄여줘' if target < 0 else '높여줘'}."
            chosen.append(case)
    heldout = make_manifest(20271119)
    goals = (-5., -2., 2., 5., -4., 4.)
    for i, case in enumerate(heldout):
        target = goals[i % 6]
        case.update(id=f"test-{i:02d}", target_db=target)
        case["instruction"] = f"{'저역' if case['band'] == 'low' else '고역'} 대역 에너지를 {abs(target):g}dB {'감소' if target < 0 else '증가'}시켜줘."
    return {"development": chosen, "heldout": heldout, "corners_hz": CORNERS,
            "initial_gain_rule": "gain_db=target_db (naive feed-forward, NOT ground truth)",
            "max_corrections": 3, "tolerance_db": .5, "max_retries": 1,
            "variants": VARIANTS, "numeric": ["numeric_unit", "numeric_secant"],
            "selection_rule": "highest development success rate, then lowest MAE, then variant name",
            "heldout_policy": "Run ALL three unchanged variants after freeze; never select using heldout results.",
            "compact_policy": "No arithmetic solution supplied. Sign guidance and measured trial pairs; three decimal places.",
            "precision": "GPU model float16; original-audio DSP and FFT float64",
            "primary_endpoint": "last measurement; invalid proposals remain failures",
            "sources": {str(p.relative_to(ROOT)): digest(p) for p in
                        (Path(__file__), ROOT / "src/llm_music/feedback_controlled.py",
                         ROOT / "src/llm_music/feedback.py", ROOT / "src/llm_music/baseline_model.py")}}


def metrics(rows: list[dict]) -> dict:
    results = [r["result"] for r in rows]
    errors = [abs(r["final_error_db"]) for r in results if r["final_error_db"] is not None]
    return {"n": len(rows), "measured": len(errors), "mae_db": float(np.mean(errors)) if errors else None,
            "median_db": float(np.median(errors)) if errors else None,
            "std_db": float(np.std(errors)) if errors else None,
            "successes": sum(r["success"] for r in results),
            "success_pct": 100 * sum(r["success"] for r in results) / len(rows),
            "seconds": float(np.mean([r["total_seconds"] for r in results])),
            "corrections": float(np.mean([r["corrections"] for r in results])),
            "invalid_attempts": sum(not c["valid"] for r in results for c in r["calls"]),
            "outside_db": float(np.mean([r["steps"][-1]["off_target_mean_abs_db"] for r in results if r["steps"]]))}


def baseline_rows(cases: list[dict]) -> dict[str, list[dict]]:
    groups = {m: [] for m in ("one_shot", "numeric_unit", "numeric_secant")}
    for case in cases:
        x = synthesize(case)
        initial = controlled_initial(x, case["sample_rate"], case["instruction"], EnergyTarget(case["band"], case["target_db"]))
        for method in groups:
            result = initial if method == "one_shot" else run_controlled(x, case["sample_rate"], initial, method)
            groups[method].append({"case": case, "result": result.to_dict()})
    return groups


def restore(row: dict) -> FeedbackResult:
    allowed = {f.name for f in fields(FeedbackResult)}
    return FeedbackResult(**{k: v for k, v in row["result"].items() if k in allowed})


def load_model(name: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True,
              torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    disable_sampling_generation_defaults(model)
    if device == "cuda":
        torch.cuda.synchronize()
    adapted = DeviceTokenizer(tokenizer, next(model.parameters()).device)
    metadata = {"name": name, "revision": getattr(model.config, "_commit_hash", None),
                "device": device, "dtype": str(next(model.parameters()).dtype),
                "torch": torch.__version__, "load_seconds": perf_counter() - start,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    return model, adapted, metadata


def evaluate_variant(folder: Path, variant: str, baseline: list[dict], model, tokenizer, metadata: dict) -> None:
    path = folder / f"{variant}.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    style = VARIANTS[variant][1]
    rows = []
    def generate(prompt: str) -> str:
        raw = generate_with_model(prompt, model, tokenizer, max_new_tokens=96)
        if next(model.parameters()).device.type == "cuda":
            torch.cuda.synchronize()
        return raw
    for row in baseline:
        case = row["case"]
        x, initial = synthesize(case), restore(row)
        result = run_controlled(x, case["sample_rate"], initial, "llm", generate, style)
        result.method = variant
        rows.append({"case": case, "result": result.to_dict()})
        write(path, rows)
        write(folder / f"{variant}-metadata.json", metadata)
        print(f"{folder.name}/{variant} {len(rows)}/{len(baseline)} " + json.dumps(metrics(rows)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/feedback/controlled_study"))
    parser.add_argument("--phase", choices=("prepare", "controlled", "compact", "larger", "freeze", "heldout"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    plan_path = args.root / "study-plan.json"
    if args.phase == "prepare":
        if plan_path.exists():
            raise FileExistsError(plan_path)
        write(plan_path, design())
        print("Saved BEFORE inference: development=12, heldout=36, targets/seeds disjoint.")
        return
    plan = read(plan_path)
    for relative, expected in plan["sources"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source changed since pre-registration: {relative}")
    dev = args.root / "development"
    if args.phase == "freeze":
        if (args.root / "freeze.json").exists():
            raise FileExistsError("already frozen")
        summaries = {}
        for variant in VARIANTS:
            rows = read(dev / f"{variant}.json")
            assert len(rows) == len(plan["development"])
            summaries[variant] = metrics(rows)
        selected = sorted(summaries, key=lambda v: (-summaries[v]["successes"], summaries[v]["mae_db"], v))[0]
        write(args.root / "freeze.json", {"selected": selected, "development": summaries,
              "plan_sha256": digest(plan_path), "selection_rule": plan["selection_rule"]})
        print(json.dumps({"selected": selected, "development": summaries}, indent=2))
        return
    split = "heldout" if args.phase == "heldout" else "development"
    if split == "heldout":
        frozen = read(args.root / "freeze.json")
        assert frozen["plan_sha256"] == digest(plan_path)
    folder = args.root / split
    baseline_path = folder / "baselines.json"
    if not baseline_path.exists():
        write(baseline_path, baseline_rows(plan[split]))
    baselines = read(baseline_path)
    if split == "development":
        variant = {"controlled": "small_long", "compact": "small_compact", "larger": "large_compact"}[args.phase]
        model, tokenizer, metadata = load_model(VARIANTS[variant][0], args.device)
        evaluate_variant(folder, variant, baselines["one_shot"], model, tokenizer, metadata)
    else:
        for name, variants in ((VARIANTS["small_long"][0], ("small_long", "small_compact")),
                               (VARIANTS["large_compact"][0], ("large_compact",))):
            model, tokenizer, metadata = load_model(name, args.device)
            for variant in variants:
                evaluate_variant(folder, variant, baselines["one_shot"], model, tokenizer, metadata)
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
