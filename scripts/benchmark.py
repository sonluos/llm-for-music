"""Reproducible synthetic smoke benchmark; not a real-music quality study."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from llm_music.baseline_model import MODEL_NAME, predict_effect_params, generate_with_model, validate_effect_params
from llm_music.proposed_model import predict_effect_params_with_audio
from llm_music.dataset import build_example, save_dataset
from llm_music.evaluate import evaluate_predictions, acoustic_feature_change
from llm_music.apply_effect import apply_predicted_effect
from llm_music.audio_io import save_audio
from llm_music.train_lora import build_lora_model, build_optimizer, train_one_epoch, save_lora_adapter


def make_cases(split, seed=42):
    """Disjoint source frequencies/noise seeds; targets explicitly stated in commands."""
    sr = 44100
    cases = []
    for i in range(12):
        generator = torch.Generator().manual_seed(seed + i + (1000 if split == "test" else 0))
        t = torch.arange(sr // 2) / sr
        shift = 37 if split == "test" else 0
        w = sum(torch.sin(2 * torch.pi * (f + shift + i * 3) * t) * a
                for f, a in [(110, .2 + .01 * i), (800, .15), (6000, .03 + .01 * i)])
        w += torch.randn(w.shape, generator=generator) * .005
        freq = 200 + i * 10 if i % 6 in (1, 3) else 3000 + i * 100
        targets = [
            {"effect": "lowpass", "freq_hz": freq, "q": .7},
            {"effect": "highpass", "freq_hz": freq, "q": .7},
            {"effect": "peaking", "freq_hz": freq, "gain_db": -4., "q": 1.},
            {"effect": "low_shelf", "freq_hz": freq, "gain_db": -5.},
            {"effect": "high_shelf", "freq_hz": freq, "gain_db": 4.},
            {"effect": "reverb", "room_size": .6, "damping": .4, "decay": .5, "wet_dry": .2},
        ]
        target = targets[i % 6]
        detail = ", ".join(f"{k}={v}" for k, v in target.items() if k != "effect")
        instruction = (f"Apply {target['effect']} with {detail}." if split == "train"
                       else f"Please use a {target['effect']} effect. Set {detail}.")
        cases.append({"id": f"{split}-{i:02d}", "waveform": w, "sample_rate": sr,
                      "instruction": instruction, "target": target})
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("data/benchmark"))
    args = parser.parse_args()
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    train, test = make_cases("train"), make_cases("test")
    examples = [build_example(c["instruction"], c["waveform"], c["sample_rate"], c["target"]) for c in train]
    save_dataset(examples, out / "train.jsonl")
    save_dataset([build_example(c["instruction"], c["waveform"], c["sample_rate"], c["target"]) for c in test], out / "test.jsonl")
    for c in test:
        save_audio(out / "audio" / f"{c['id']}-original.wav", c["waveform"], c["sample_rate"])
    all_results, summary = [], {}

    def evaluate(name, predict):
        predictions = []
        for c in test:
            row = {"model": name, "case_id": c["id"], "instruction": c["instruction"], "target": c["target"]}
            try:
                pred = predict(c)
                row["prediction"] = pred
            except ValueError as exc:
                pred = {}
                row.update(prediction=pred, error=str(exc))
            predictions.append(pred)
            row["valid"] = validate_effect_params(pred)
            if row["valid"]:
                processed = apply_predicted_effect(c["waveform"], c["sample_rate"], pred)
                row["acoustic_change"] = acoustic_feature_change(c["waveform"], processed, c["sample_rate"])
                # Float WAV preserves gain; no silent clipping/normalization.
                import soundfile as sf
                sf.write(out / "audio" / f"{c['id']}-{name}.wav", processed.numpy(), c["sample_rate"], subtype="FLOAT")
            all_results.append(row)
            print(f"{name} {c['id']} valid={row['valid']}", flush=True)
            (out / "predictions.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        summary[name] = evaluate_predictions(predictions, [c["target"] for c in test])
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    evaluate("baseline", lambda c: predict_effect_params(c["instruction"]))
    evaluate("audio", lambda c: predict_effect_params_with_audio(c["instruction"], c["waveform"], c["sample_rate"]))
    model, tokenizer = build_lora_model()
    optimizer = build_optimizer(model)
    losses = []
    for epoch in range(args.epochs):
        losses.append(train_one_epoch(model, tokenizer, examples, optimizer))
        print(f"epoch {epoch+1}: mean loss={sum(losses[-1])/len(losses[-1]):.4f}", flush=True)
    save_lora_adapter(model, out / "adapter")
    model.eval()
    evaluate("lora", lambda c: predict_effect_params_with_audio(c["instruction"], c["waveform"], c["sample_rate"],
             generate_fn=lambda content: generate_with_model(content, model, tokenizer)))
    metadata = {"model": MODEL_NAME, "seed": 42, "epochs": args.epochs, "train_count": len(train),
                "test_count": len(test), "losses": losses, "torch": torch.__version__,
                "limitations": "Synthetic signals and explicit parameter commands only. Tests instruction following, not subjective musical quality or audio-conditioning benefit."}
    (out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
