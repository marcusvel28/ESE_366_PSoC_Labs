import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pandas as pd
from hwsw_paper import *
pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 400)

def best(G, p=None, seeds=10):
    ex = exhaustive(G, p); runs = [anneal(G, p, seed=k)[0] for k in range(seeds)]
    b = min(runs, key=lambda r: r[1]); return b, ex, sum(abs(r[1] - ex[1]) < 1e-9 for r in runs)
cpu_of = lambda s: [n for i, n in enumerate(NODES) if not s.hw[i]]

# 1. weights (Activity 2): node + edge weights per dataset
rows = []
for ds in ['MNIST', 'CIFAR']:
    G = Graph(ds)
    for n in NODES:
        s = G.st[n]; rows.append(dict(dataset=ds, node=n, kind=s['kind'], W1N_CL=s['CL'], K_CL=round(s['KCL'], 5), K_U=round(s['KUn'], 4),
            K_P_eff=round(G.kpeff(n, 16), 4), K_SO=s['KSO'], W2N=round(G.W2N(n, 16, DEFAULT), 4), fixed_HW=n in fixed_hw(G, DEFAULT)))
pd.DataFrame(rows).to_csv(f'{HERE}/paper_node_weights.csv', index=False)
pd.DataFrame([dict(dataset=ds, src=a, dst=b, W1E_bits_per_epoch=w1, W2E_syncs_per_epoch=w2) for ds in ['MNIST', 'CIFAR'] for a, b, w1, w2 in Graph(ds).E]).to_csv(f'{HERE}/paper_edge_weights.csv', index=False)

# 2. main result (Activity 4) + SA validation vs exhaustive + cost of reference partitions
main = []; cfg = {}
for ds in ['MNIST', 'CIFAR']:
    G = Graph(ds); (s, c), ex, hits = best(G, seeds=100)
    parts = cost(G, s, DEFAULT, parts=True)[1]; flags, bad = cpu_flags(s)
    allg = cost(G, State(), DEFAULT); first = cost(G, State(hw=[0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1]), DEFAULT)
    main.append(dict(dataset=ds, cpu_nodes=' '.join(cpu_of(s)), BS=s.BS, threads_per_block=s.BS ** 2, unroll=s.U, cost=round(c, 4),
                     exhaustive_cost=round(ex[1], 4), SA_hits_of_100=hits, **{k: round(v, 4) for k, v in parts.items()},
                     cost_all_GPU=round(allg, 4), cost_first_run_partition=round(first, 4), nvcc_flags=flags))
    cfg[ds] = dict(cpu_nodes=cpu_of(s), BS=s.BS, U=s.U, nvcc_flags=flags)
pd.DataFrame(main).T.to_csv(f'{HERE}/paper_results_main.csv', header=False); print(pd.DataFrame(main).T.to_string())
json.dump(cfg, open(f'{HERE}/paper_best_config.json', 'w'), indent=1)

# 3. matrix sizes (Activity 6)
sz = []
for ds, Hs, Bs in [('MNIST', [32, 64, 128, 256, 512], [50, 100, 200, 400]), ('CIFAR', [64, 128, 256, 512, 1024], [50, 100, 200, 400])]:
    for kind, vals in [('H', Hs), ('B', Bs)]:
        for v in vals:
            G = Graph(ds, **{kind: v}); (s, c), ex, hits = best(G, seeds=10)
            sz.append(dict(dataset=ds, vary=kind, value=v, cpu_nodes=' '.join(cpu_of(s)), BS=s.BS, U=s.U, cost=round(c, 4), SA_hits_of_10=hits))
pd.DataFrame(sz).to_csv(f'{HERE}/paper_results_sizes.csv', index=False); print(pd.DataFrame(sz).to_string(index=False))

# 4. +/-25 % (Activity 8): Jetson capacity, designer multipliers and cost multipliers; does the partition change?
sens = []
for ds in ['MNIST', 'CIFAR']:
    G0 = Graph(ds); (s0, c0), _, _ = best(G0)
    base = (tuple(s0.hw), s0.BS, s0.U)
    for name in ['cap_scale', 'Q1', 'Q2', 'Q3', 'Q4', 'M_CL', 'M_U', 'M_P', 'M_SO', 'Lim1']:
        for f in (0.75, 1.25):
            if name == 'cap_scale': G = Graph(ds, cap_scale=f); p = None
            else: G = Graph(ds); p = {name: DEFAULT[name] * f}
            (s, c), _, _ = best(G, p, seeds=5)
            sens.append(dict(dataset=ds, param=name, factor=f, cpu_nodes=' '.join(cpu_of(s)), BS=s.BS, U=s.U, same_as_nominal=(tuple(s.hw), s.BS, s.U) == base))
pd.DataFrame(sens).to_csv(f'{HERE}/paper_results_sensitivity.csv', index=False)
print(pd.DataFrame(sens).to_string(index=False))
