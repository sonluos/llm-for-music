"""Audit the completed feedback experiment using NumPy FFT, not Torch metrics.

Usage: python scripts/audit_feedback.py [--output data/feedback/experiment]
No model calls or parameter changes are performed.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
from llm_music.apply_effect import apply_predicted_effect
from llm_music.feedback import BANDS

spec = importlib.util.spec_from_file_location('benchmark_feedback', root / 'scripts/benchmark_feedback.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=root / 'data/feedback/experiment')
out = parser.parse_args().output
manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
records = json.loads((out / 'results.json').read_text(encoding='utf-8'))
assert len(records) == len(manifest['cases'])
assert [r['case'] for r in records] == manifest['cases']
for path, expected in manifest['source_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path


def independent_energy(x: np.ndarray, sr: int, band: str) -> float:
    x = np.asarray(x)
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    low, high = BANDS[band]
    return float(2 / len(x)**2 * np.sum(np.abs(np.fft.rfft(x))[(freqs >= low) & (freqs < high)]**2))


checked_steps = 0
checked_feedback_calls = 0
for record in records:
    case, results = record['case'], record['results']
    x = benchmark.synthesize(case)
    sr, band = case['sample_rate'], case['band']
    before = independent_energy(x.numpy(), sr, band)
    for method, result in results.items():
        assert result['steps'][:1] == results['one_shot']['steps'][:1]
        initial_calls = results['one_shot']['calls']
        assert result['calls'][:len(initial_calls)] == initial_calls
        assert result['corrections'] <= manifest['config']['max_corrections']
        assert result['final_error_db'] == (result['steps'][-1]['error_db'] if result['steps'] else None)
        assert result['success'] == bool(result['failure_reason'] is None and result['steps'] and
                                         abs(result['final_error_db']) <= manifest['config']['tolerance_db'])
        for step in result['steps']:
            y = apply_predicted_effect(x, sr, step['params'])
            measured = 10 * math.log10(independent_energy(y.numpy(), sr, band) / before)
            assert abs(measured - step['delta_db']) < 1e-7
            assert abs(case['target_db'] - measured - step['error_db']) < 1e-7
            assert y.shape == x.shape and abs(float(y.abs().max()) - step['peak']) < 1e-9
            checked_steps += 1
        for call in result['calls']:
            assert call['valid'] or call['error']
            if method == 'llm_feedback' and call['stage'] > 0:
                text = call['prompt'].split('DSP feedback (measured, not an estimate):\n')[1].split('\nPropose')[0]
                feedback = json.loads(text)
                previous = result['steps'][call['stage'] - 1]
                assert feedback['current_params'] == previous['params']
                assert feedback['measured_delta_db'] == previous['delta_db']
                assert feedback['error_db'] == previous['error_db']
                checked_feedback_calls += 1

wav_paths = list((out / 'audio').glob('*.wav'))
for path in wav_paths:
    audio, sr = sf.read(path)
    assert sr == 44100 and len(audio) > 0 and np.isfinite(audio).all()
for path in (out / 'figures').glob('*.png'):
    with Image.open(path) as image:
        assert image.width > 500 and image.height > 300
        image.verify()
audit = {'cases': len(records), 'shared_initial_verified': True, 'source_hashes_verified': True,
         'independent_numpy_fft_checks': checked_steps, 'actual_feedback_prompts_verified': checked_feedback_calls,
         'reloaded_wav_count': len(wav_paths), 'png_count': len(list((out / 'figures').glob('*.png')))}
(out / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
print(json.dumps(audit, indent=2))
