"""Recompute results from saved scores and timings."""
import argparse
import json
import statistics as st
import numpy as np
from prepare import (
    ANSWERS_PER_TASK, ARMS, BANK_TASKS, ROOT, SEEDS, TEST_ANSWERS,
    check_splits, load_saved_data,
)


def paired_interval(panels, draws, seed):
    """Keep methods paired. Each panel contains paired per-problem score gaps."""
    rng = np.random.default_rng(seed)
    panels = np.asarray(panels)
    seeds, problems = panels.shape
    estimates = []
    for _ in range(draws):
        seed_ids = rng.integers(seeds, size=seeds)
        problem_ids = rng.integers(problems, size=problems)
        estimates.append(100 * panels[np.ix_(seed_ids, problem_ids)].mean())
    return np.quantile(estimates, [.025, .975]).tolist()


def problem_scores(rows):
    grouped = {}
    for r in rows: grouped.setdefault(r['task_id'], []).append(int(r['correct']))
    return {k: st.mean(v) for k, v in grouped.items()}


def load_paper_runs(prefix):
    runs = {}
    for arm in ARMS:
        runs[arm] = {}
        for seed in SEEDS:
            run=ROOT/'workspace/runs'/f'{prefix}-s{seed}-{arm}'
            counts=json.loads((run/'training.json').read_text())
            samples=[]
            with (run/'responses.jsonl').open(encoding='utf-8') as stream:
                for line in stream:
                    row=json.loads(line)
                    if row['label']=='test':
                        samples.append({key: row[key] for key in ('task_id','sample_index','seed','correct')})
            runs[arm][str(seed)] = {'training': counts, 'responses': samples}
    return runs


def summarize_paper(runs, draws):
    panel=check_splits()['test_ids']
    tasks=sorted(f'train/{index}' for index in panel)
    expected={(task,i) for task in tasks for i in range(TEST_ANSWERS)}
    scores={}
    result={}
    for arm,(_,uses,problems) in ARMS.items():
        rows=[]
        expected_counts=(problems,problems*ANSWERS_PER_TASK,problems//BANK_TASKS*uses)
        for seed in SEEDS:
            entry=runs[arm][str(seed)]
            counts,samples=entry['training'],entry['responses']
            actual_counts=(counts['distinct_problems'],counts['fresh_responses'],counts['updates'])
            if counts['stop'] or actual_counts!=expected_counts:
                raise ValueError(f'Incomplete training run: {arm}, {seed}')
            if ({(row['task_id'],row['sample_index']) for row in samples}!=expected or
                len(samples)!=len(expected) or any(type(row['correct']) is not bool for row in samples)):
                raise ValueError(f'Incomplete paper test evaluation: {arm}, {seed}')
            by_problem=problem_scores(samples)
            scores[arm,seed]=[by_problem[task] for task in tasks]
            rows.append(dict(seed=seed,pass1_percent=100*st.mean(by_problem.values()),**counts))
        values=[row['pass1_percent'] for row in rows]
        result[arm]={'runs':rows,'pass1_mean':st.mean(values),'pass1_sd':st.stdev(values),
                     'mean_training_seconds':st.mean(row['seconds'] for row in rows),
                     'sample_sd_training_seconds':st.stdev(row['seconds'] for row in rows)}
    for arm in ARMS:
        if arm == 'fresh':
            continue
        reference = 'reuse-equal-updates' if arm == 'momentum' else 'fresh'
        gaps=np.array([scores[arm,seed] for seed in SEEDS])-np.array(
            [scores[reference,seed] for seed in SEEDS])
        result[arm]['gap_pp']=float(100*gaps.mean())
        result[arm]['paired95_pp']=paired_interval(gaps,draws,seed=65890000)
    order=('fresh','reuse-equal-updates','reuse-equal-tasks','momentum')
    return {ARMS[arm][0]: result[arm] for arm in order}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--prefix', help='Analyze a new sweep instead of the bundled runs')
    args=parser.parse_args()
    if args.draws<1:
        parser.error('--draws must be at least 1')
    runs=load_paper_runs(args.prefix) if args.prefix else load_saved_data('data/paper_runs.json')
    print(json.dumps(summarize_paper(runs,args.draws),indent=2))


if __name__=='__main__':main()
