import sys, os, json, itertools, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hwsw import *

OUT = os.path.dirname(os.path.abspath(__file__))
def desc(s):
    return ' '.join(f"{n}:{'C' if not s.dev[i] else ('G16' if s.prec[i] else 'G')}" for i, n in enumerate(NODES))
def epoch_ms(P, T): return T * P.iters / 1e3
def run(P, eps=0.01, seeds=3, iters=4000, restarts=5):
    best = None
    for sd in range(seeds):
        b, Tref, _ = anneal(P, eps, iters, restarts, seed=sd)
        if best is None or b[1] < best[0][1]: best = (b, Tref)
    return best
def baselines(P):
    g = evaluate(P, State())['T']
    c1 = evaluate(P, State(dev=[0] * 11, T=1))['T']; c6 = evaluate(P, State(dev=[0] * 11, T=6))['T']
    return g, c1, c6

rows = {}
# ---------------------------------------------------------------- 0. model validation against totals.csv
tot = pd.read_csv(os.path.join(DATA_DIR, 'totals.csv')).set_index(['config', 'binary']).mean_train_ms
val = []
for ds, k in [('MNIST', 'mnist'), ('CIFAR', 'cifar')]:
    P = Problem(ds); g, c1, c6 = baselines(P)
    for name, mod, meas in [('GPU base', g, tot[('base', f'gpu_{k}')]), ('CPU 1T', c1, tot[('base', f'cpu_{k}')]),
                            ('CPU OMP', c6, tot[('base', f'cpu_{k}_omp')])]:
        val.append(dict(dataset=ds, impl=name, model_epoch_ms=round(epoch_ms(P, mod), 1), measured_epoch_ms=meas,
                        err_pct=round(100 * (epoch_ms(P, mod) / meas - 1), 1)))
pd.DataFrame(val).to_csv(f'{OUT}/results_validation.csv', index=False); print(pd.DataFrame(val).to_string(index=False))

# ---------------------------------------------------------------- 1. main result (Activity 4/5) + SA repeatability + exhaustive check
main = []; best_cfg = {}
for ds in ['MNIST', 'CIFAR']:
    P = Problem(ds); (s, c, m), Tref = run(P, 0.01)
    g, c1, c6 = baselines(P)
    # repeatability over seeds
    costs = [anneal(P, 0.01, 4000, 5, seed=k)[0][1] for k in range(10, 16)]
    # exhaustive check over all 2^11 CPU/GPU placements with SA's tuning params & precision pattern
    ex = min(((cost(P, State(dev=list(d), prec=s.prec, BS=s.BS, TPB=s.TPB, U=s.U, T=s.T, sfu=s.sfu), 0.01, Tref)[0], d)
              for d in itertools.product([0, 1], repeat=11)), key=lambda x: x[0])
    main.append(dict(dataset=ds, partition=desc(s), BS=s.BS, threads_per_block_2D=s.BS ** 2, TPB_1D=s.TPB, unroll=s.U,
                     cpu_threads=s.T, sfu=s.sfu, iter_us=round(m['T'], 1), epoch_ms=round(epoch_ms(P, m['T']), 1),
                     allGPU_baseline_epoch_ms=round(epoch_ms(P, g), 1), cpu1_epoch_ms=round(epoch_ms(P, c1), 1),
                     cpu_omp_epoch_ms=round(epoch_ms(P, c6), 1), speedup_vs_gpu=round(g / m['T'], 2),
                     speedup_vs_cpu_omp=round(c6 / m['T'], 1), acc_drop_pred=round(m['acc'], 4), n_syncs=m['nsync'],
                     comm_us=round(m['comm'], 1), sa_cost=round(c, 4), sa_cost_spread_6seeds=f"{min(costs):.4f}-{max(costs):.4f}",
                     exhaustive_placement_cost=round(ex[0], 4), sa_matches_exhaustive_placement=bool(abs(ex[0] - c) < 1e-6)))
    best_cfg[ds] = dict(dev={n: int(s.dev[i]) for i, n in enumerate(NODES)}, prec_fp16={n: int(s.prec[i]) for i, n in enumerate(NODES)},
                        BS=s.BS, TPB_1D=s.TPB, unroll=s.U, cpu_threads=s.T, sfu=s.sfu,
                        per_node_us={n: round(v, 2) for n, v in m['t'].items()},
                        blocks_per_grid={n: gpu_body_us(P.spec[n], s.BS, s.TPB, s.U, s.prec[IDX[n]], s.sfu, P.A)[1]['blocks'] for n in NODES if s.dev[IDX[n]]},
                        occupancy={n: round(gpu_body_us(P.spec[n], s.BS, s.TPB, s.U, s.prec[IDX[n]], s.sfu, P.A)[1]['occ'], 2) for n in NODES if s.dev[IDX[n]]})
json.dump(best_cfg, open(f'{OUT}/best_config.json', 'w'), indent=1)
pd.DataFrame(main).T.to_csv(f'{OUT}/results_main.csv', header=False); print(pd.DataFrame(main).T.to_string())

# ---------------------------------------------------------------- 2. matrix sizes (Activity 6)
sz = []
for ds, Hs, Bs in [('MNIST', [32, 64, 128, 256, 512], [50, 100, 200, 400]), ('CIFAR', [64, 128, 256, 512, 1024], [50, 100, 200, 400])]:
    for kind, vals in [('H', Hs), ('B', Bs)]:
        for v in vals:
            P = Problem(ds, **{kind: v}); (s, c, m), Tref = run(P, 0.01, seeds=2, iters=3000, restarts=4)
            g, c1, c6 = baselines(P)
            sz.append(dict(dataset=ds, vary=kind, value=v, B=P.B, H=P.H, partition=desc(s), BS=s.BS, TPB=s.TPB, U=s.U, T=s.T,
                           sa_epoch_ms=round(epoch_ms(P, m['T']), 1), gpu_epoch_ms=round(epoch_ms(P, g), 1), cpu_omp_epoch_ms=round(epoch_ms(P, c6), 1),
                           speedup_vs_gpu=round(g / m['T'], 2), acc_drop=round(m['acc'], 4)))
pd.DataFrame(sz).to_csv(f'{OUT}/results_sizes.csv', index=False)
print(pd.DataFrame(sz)[['dataset', 'vary', 'value', 'sa_epoch_ms', 'gpu_epoch_ms', 'cpu_omp_epoch_ms', 'speedup_vs_gpu', 'BS', 'TPB', 'U', 'T', 'acc_drop']].to_string(index=False))

# ---------------------------------------------------------------- 3. accuracy / precision requirement (Activity 7)
pr = []
for ds in ['MNIST', 'CIFAR']:
    P = Problem(ds)
    for eps in [0.0, 0.001, 0.0025, 0.005, 0.01, 0.02]:
        (s, c, m), Tref = run(P, eps if eps > 0 else 1e-4, seeds=2, iters=3000, restarts=4)
        g = evaluate(P, State())['T']
        pr.append(dict(dataset=ds, max_acc_loss=eps, partition=desc(s), n_fp16_nodes=sum(s.prec[i] for i in range(11) if s.dev[i]),
                       sfu=s.sfu, sa_epoch_ms=round(epoch_ms(P, m['T']), 1), speedup_vs_gpu=round(g / m['T'], 2), acc_drop_pred=round(m['acc'], 4)))
pd.DataFrame(pr).to_csv(f'{OUT}/results_precision.csv', index=False)
print(pd.DataFrame(pr)[['dataset', 'max_acc_loss', 'n_fp16_nodes', 'sfu', 'sa_epoch_ms', 'speedup_vs_gpu', 'acc_drop_pred']].to_string(index=False))

# ---------------------------------------------------------------- 4. +/-25 % (Activity 8)
sens = []
def snap(L, v): return min(L, key=lambda x: abs(x - v))
for ds in ['MNIST', 'CIFAR']:
    P0 = Problem(ds); (s0, c0, m0), _ = run(P0, 0.01, seeds=2, iters=3000, restarts=4)
    base_T = m0['T']
    # (a) architecture / model parameters perturbed, SA re-run
    for key in ['dram_bw', 'l2_bytes', 'launch_us', 'sync_cycles', 'xfer_sync_us', 'xfer_bw', 'clk_ghz', 'regs_sm', 'smem_sm', 'warp_sat', 'regs_per_u', 'fp16_speedup']:
        for f in (0.75, 1.25):
            P = Problem(ds, arch={key: ARCH[key] * f}); (s, c, m), Tref = run(P, 0.01, seeds=2, iters=3000, restarts=4)
            g = evaluate(P, State())['T']
            sens.append(dict(dataset=ds, kind='arch_param_SA_rerun', param=key, factor=f, partition=desc(s), BS=s.BS, TPB=s.TPB, U=s.U,
                             sa_epoch_ms=round(epoch_ms(P, m['T']), 1), speedup_vs_gpu=round(g / m['T'], 2),
                             same_partition_as_nominal=(s.dev == s0.dev)))
    # (b) the chosen tuning parameters perturbed +/-25 % (snapped to legal values), partition fixed
    for key, L in [('BS', BS_LIST), ('TPB', TPB_LIST), ('U', U_LIST)]:
        for f in (0.75, 1.25):
            s = s0.copy(); setattr(s, key, snap(L, getattr(s0, key) * f)); m = evaluate(P0, s)
            sens.append(dict(dataset=ds, kind='tuning_param_fixed_partition', param=key, factor=f,
                             value=getattr(s, key), sa_epoch_ms=None if m is None else round(epoch_ms(P0, m['T']), 1),
                             change_vs_nominal_pct=None if m is None else round(100 * (m['T'] / base_T - 1), 1)))
pd.DataFrame(sens).to_csv(f'{OUT}/results_sensitivity.csv', index=False)
print(pd.DataFrame(sens).drop(columns=['partition']).to_string(index=False))
