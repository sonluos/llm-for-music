"""Descriptive case studies after the complete, unfiltered 36-case experiment.

Usage: python scripts/analyze_feedback.py [--output data/feedback/experiment]
This post-hoc analysis never changes any model output or aggregate case set.
"""
import argparse
import importlib.util
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('benchmark_feedback', root / 'scripts/benchmark_feedback.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=root / 'data/feedback/experiment')
out = parser.parse_args().output
records = json.loads((out / 'results.json').read_text(encoding='utf-8'))
assert len(records) == 36
analysis = {'by_band': {}, 'initial_parameters': {}, 'llm_meaningful_improvement_threshold_db': .1}
for band in ('low', 'high'):
    subset = [r for r in records if r['case']['band'] == band]
    analysis['by_band'][band] = benchmark.summarize(subset)
for r in records:
    steps = r['results']['one_shot']['steps']
    key = json.dumps(steps[0]['params'], sort_keys=True) if steps else '<no initial measurement>'
    analysis['initial_parameters'][key] = analysis['initial_parameters'].get(key, 0) + 1
changes = []
for r in records:
    a = r['results']['one_shot']['final_error_db']
    b = r['results']['llm_feedback']['final_error_db']
    errors = [abs(s['error_db']) for s in r['results']['llm_feedback']['steps']]
    changes.append({'id': r['case']['id'], 'reduction_db': abs(a) - abs(b) if a is not None and b is not None else None,
                    'best_intermediate_abs_error_db': min(errors) if errors else None})
analysis['paired_llm_error_reductions'] = changes
analysis['llm_improved_by_at_least_0_1_db'] = sum(r['reduction_db'] is not None and r['reduction_db'] >= .1 for r in changes)
analysis['llm_worsened_by_at_least_0_1_db'] = sum(r['reduction_db'] is not None and r['reduction_db'] <= -.1 for r in changes)
analysis['llm_within_0_1_db_of_initial'] = sum(r['reduction_db'] is not None and abs(r['reduction_db']) < .1 for r in changes)

chosen = []
rules = [('First numeric success', lambda r: r['results']['deterministic']['success']),
         ('First LLM improvement >=0.1 dB', lambda r: r['results']['one_shot']['final_error_db'] is not None and
          r['results']['llm_feedback']['final_error_db'] is not None and
          abs(r['results']['one_shot']['final_error_db']) - abs(r['results']['llm_feedback']['final_error_db']) >= .1),
         ('First numeric failure', lambda r: not r['results']['deterministic']['success'])]
for label, predicate in rules:
    r = next((r for r in records if predicate(r)), None)
    if r is not None and r not in [item[1] for item in chosen]:
        chosen.append((label, r))
analysis['case_study_ids'] = [r['case']['id'] for label, r in chosen]
analysis['case_study_selection'] = 'Post-hoc descriptive examples by stated first-match rules; all 36 cases remain in aggregates.'

fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 3.3 * len(chosen)), squeeze=False)
for row, (label, record) in enumerate(chosen):
    case = record['case']
    for method, color in zip(benchmark.METHODS, benchmark.COLORS):
        steps = record['results'][method]['steps']
        if not steps:
            continue
        if method == 'one_shot':
            axes[row, 0].axhline(abs(steps[0]['error_db']), color=color, linestyle=':', label='one_shot reference')
            axes[row, 1].axhline(steps[0]['params']['gain_db'], color=color, linestyle=':', label='one_shot reference')
        else:
            for ax, ys in ((axes[row, 0], [abs(s['error_db']) for s in steps]),
                           (axes[row, 1], [s['params']['gain_db'] for s in steps])):
                ax.plot([s['stage'] for s in steps], ys, '.-', color=color, label=method)
    axes[row, 0].axhline(.5, color='black', linestyle='--', linewidth=1, label='0.5 dB tolerance')
    axes[row, 0].set(ylabel='Absolute target error (dB)')
    axes[row, 1].set(ylabel='EQ gain (dB)')
    for ax in axes[row]:
        ax.set(xlabel='Correction index (0=shared initial)', xticks=range(4),
               title=f"{label}: {case['id']}, {case['band']} {case['target_db']:+g} dB")
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / 'figures/case_studies.png', dpi=180, bbox_inches='tight')
plt.close(fig)
(out / 'analysis.json').write_text(json.dumps(analysis, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in analysis.items() if k not in ('by_band', 'paired_llm_error_reductions')}, indent=2))
