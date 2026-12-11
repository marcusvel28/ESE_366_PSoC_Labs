"""Memory-level partition (shared memory vs global/L1/L2) with the paper's cost function and SA.  Run: python3 run_memory_experiments.py"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pandas as pd
from hwsw_paper import *
pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_colwidth', 120)
rows = []; sens = []; sizes = []
for ds in ['MNIST', 'CIFAR']:
    M = MemGraph(ds); ex = mem_exhaustive(M); runs = [mem_anneal(M, seed=k) for k in range(100)]
    hits = sum(abs(r[1] - ex[1]) < 1e-9 for r in runs); best = min(runs, key=lambda r: r[1])
    rows.append(dict(dataset=ds, cost=round(best[1], 4), exhaustive_cost=round(ex[1], 4), SA_hits_of_100=hits, **mem_report(M, best[0])))
    base = tuple(map(tuple, [best[0][0]])) + best[0][1:]
    for name in ['Q1', 'Q2', 'Q3', 'Q4', 'M_CL', 'M_U', 'M_P', 'M_SO']:
        for f in (0.75, 1.25):
            r = min((mem_anneal(M, {name: MEM_DEFAULT[name] * f}, seed=k) for k in range(5)), key=lambda r: r[1])
            sens.append(dict(dataset=ds, param=name, factor=f, BS=r[0][1], U=r[0][2], n_on_chip=sum(r[0][0]), same_as_nominal=(r[0][0], r[0][1], r[0][2]) == best[0]))
    for kind, vals in [('H', [32, 64, 128, 256, 512]), ('B', [50, 100, 200, 400])]:
        for v in vals:
            Mv = MemGraph(ds, **{kind: v}); r = min((mem_anneal(Mv, seed=k) for k in range(5)), key=lambda r: r[1])
            sizes.append(dict(dataset=ds, vary=kind, value=v, n_on_chip=sum(r[0][0]), BS=r[0][1], U=r[0][2], **{k: v2 for k, v2 in mem_report(Mv, r[0]).items() if 'MB' in k}))
pd.DataFrame(rows).T.to_csv(f'{HERE}/paper_mem_results.csv', header=False); print(pd.DataFrame(rows).T.to_string())
pd.DataFrame(sizes).to_csv(f'{HERE}/paper_mem_sizes.csv', index=False); print(pd.DataFrame(sizes).to_string(index=False))
pd.DataFrame(sens).to_csv(f'{HERE}/paper_mem_sensitivity.csv', index=False); print(pd.DataFrame(sens).to_string(index=False))
