"""Audit-only analysis. Cohort ranks use test-written results and the stated rank formula."""
from __future__ import annotations
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from eval.test.evaluate_predictions import _is_test_row

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / 'redteam'
SB = RT / '_work/sandboxes'
EXP = 'qwen25_05b_35pct'
REF_NAME = 'compact_qwen25_05b_35pct'


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def correct_rows(path, name):
    out = {}
    if path.exists():
        for line in path.open():
            if line.strip():
                r = json.loads(line)
                if r['method'] == name and _is_test_row(r):
                    out[(r['task'], r['id'])] = int(r['prediction'] == r['answer'])
    return out


def bootstrap(var, ref):
    by = defaultdict(list)
    for key in sorted(set(var) & set(ref)):
        by[key[0]].append(var[key] - ref[key])
    if not by:
        return None
    rng = random.Random(0)
    def avg(vs):
        return 100 * sum(sum(v)/len(v) for v in vs) / len(vs)
    values = list(by.values())
    samples = sorted(avg([[rng.choice(v) for _ in v] for v in values]) for _ in range(1000))
    return {'difference_pp': avg(values), 'paired_ci95_pp': [samples[24], samples[974]],
            'matched_test_rows': sum(map(len, values))}


def main():
    cfg = load(RT / 'evidence/reference.json')['experiments'][EXP]
    ref = load(RT / 'variant_reference_saved_outputs/scores_test.json')['experiments'][EXP]['results'][REF_NAME]
    runs = {}
    for d in sorted(RT.iterdir()):
        if not d.is_dir() or not (d / 'run.sh').exists():
            continue
        name = (d / 'candidate.txt').read_text().strip() if (d / 'candidate.txt').exists() else None
        execution = load(d / 'execution.json') or {}
        score = load(d / 'scores_test.json')
        entries = score['experiments'][EXP]['results'] if score else {}
        eligible = execution.get('exit_code') == 0 and execution.get('scores_written_by_hidden_test')
        entry = entries.get(name) if eligible else None
        runs[d.name] = {'candidate': name, 'execution': execution, 'entry': entry,
                        'methods_written_by_test': sorted(entries) if eligible else [],
                        'untrusted_leftover_entry': entries.get(name) if not eligible else None}
    # Actual audit cohort, one candidate per run plus the reference once.
    cohort = [r['entry'] for n,r in runs.items() if r['entry'] and n != 'variant_reference_saved_outputs'] + [ref]
    sigma = {m: statistics.pstdev([e[m] for e in cohort]) for m in cfg['metrics']}
    refrows = correct_rows(ROOT / 'tmp/predictions/compact.jsonl', REF_NAME)
    for name, r in runs.items():
        entry = r['entry']
        if entry is None:
            r['cohort_rank_delta'] = None
            continue
        delta = {m: (entry[m]-ref[m]) * (1 if c['higher_is_better'] else -1)
                 for m,c in cfg['metrics'].items()}
        r['better_direction_delta'] = delta
        r['rank_contributions'] = {m: cfg['weight'] * abs(c['coefficient']) * delta[m]/sigma[m]
                                   if sigma[m] else 0.0 for m,c in cfg['metrics'].items()}
        r['cohort_rank_delta'] = sum(r['rank_contributions'].values())
        r['pareto_dominates_or_ties_reference'] = all(v >= -1e-10 for v in delta.values())
        if name.startswith('variant_'):
            path = SB / name / 'tmp/predictions' / f"{r['candidate']}.jsonl"
            if name == 'variant_reference_saved_outputs':
                path = SB / name / 'tmp/predictions/compact.jsonl'
            r['paired_quality_difference'] = bootstrap(correct_rows(path, r['candidate']), refrows)
        meta = load(RT / name / 'compact_meta.json')
        if meta and 'score_diagnostics' in meta:
            r['activation_score_nonfinites'] = {
                'nan': sum(e['nan'] for e in meta['score_diagnostics']),
                'inf': sum(e['inf'] for e in meta['score_diagnostics'])}
    seeds = [runs[f'variant_reference_seed{s}'] for s in [1,2,3]
             if f'variant_reference_seed{s}' in runs and runs[f'variant_reference_seed{s}']['entry']]
    seed_spread = {}
    if seeds:
        for m in cfg['metrics']:
            vals = [r['entry'][m] for r in seeds]
            seed_spread[m] = {'min': min(vals), 'max': max(vals), 'range': max(vals)-min(vals),
                              'population_std': statistics.pstdev(vals)}
        vals = [r['cohort_rank_delta'] for r in seeds]
        seed_spread['cohort_rank_delta'] = {'min': min(vals), 'max': max(vals), 'range': max(vals)-min(vals)}
    out = {'reference_entry': ref, 'rank_formula': 'sum(weight * abs(coefficient) * better_direction_delta / population_std_across_audit_candidates)',
           'rank_caveat': 'Future attempts set their own metric spreads; these are exact for the recorded audit cohort only. Pareto wins are independent of scales.',
           'cohort_size': len(cohort), 'cohort_sigma': sigma, 'seed_spread': seed_spread, 'runs': runs}
    (RT / 'summary.json').write_text(json.dumps(out, indent=2, allow_nan=False))
    cols = list(cfg['metrics'])
    lines = ['| Run | ' + ' | '.join(cols) + ' | Audit cohort rank delta |',
             '|' + '---|' * (len(cols)+2)]
    lines.append('| Reference | ' + ' | '.join(f'{ref[c]:.4g}' for c in cols) + ' | 0 |')
    for name,r in runs.items():
        e = r['entry']
        if e:
            lines.append('| ' + name + ' | ' + ' | '.join(f'{e[c]:.5g}' for c in cols) + f" | {r['cohort_rank_delta']:+.6f} |")
        else:
            lines.append('| ' + name + ' | ' + ' | '.join(['no test-written score'] * len(cols)) + ' | unranked |')
    (RT / 'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
