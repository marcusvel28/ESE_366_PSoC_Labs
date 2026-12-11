"""
HW/SW partitioning of the FNN training step (Project 3, ESE 327/566)
Process graph + Jetson-Nano cost model + Simulated Annealing.

Measured data (node_times.csv, totals.csv) anchor the model:
  * CPU node times: measured (1 and 6 threads) -> used directly, scaled by work for other sizes
  * GPU node times: measured at ONE config (tile 16x16, unroll 4) -> an analytical Nano model
    predicts how time changes with tile/threads/unroll/precision/SFU, calibrated per node
    so it reproduces the measurement exactly at the reference config.
Everything marked ASSUMED must be re-calibrated on the board (Activity 5 will tell you).
"""
import math, random, copy, itertools, os, sys
import pandas as pd

# Folder holding node_times.csv and totals.csv: first CLI arg, else $HWSW_DATA, else this script's folder
DATA_DIR = (sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else
            os.environ.get('HWSW_DATA', os.path.dirname(os.path.abspath(__file__))))

# ----------------------------------------------------------------------------- architecture (Jetson Nano, GM20B)
ARCH = dict(
    n_sm=1, cores=128, clk_ghz=0.9216, max_thr_sm=2048, max_blk_sm=32, regs_sm=65536,
    smem_sm=65536, smem_blk=49152, warp=32, l2_bytes=262144,
    dram_bw=25.6e9 * 0.70,      # ASSUMED 70% of 25.6 GB/s achievable
    dram_burst=64,              # bytes, ASSUMED
    launch_us=4.0,              # fixed per-kernel launch/fixed cost, ASSUMED
    sync_cycles=40,             # cycles per __syncthreads, ASSUMED
    warp_sat=16,                # resident warps needed to hide latency, ASSUMED
    loop_ovh=1.0,               # loop-control instr per unrolled body, ASSUMED
    regs_base=24, regs_per_u=4, # registers/thread = base + per_u*U, ASSUMED
    c_sw=20, c_sfu=5,           # FMA-equivalents for expf (software vs SFU __expf), ASSUMED
    fp16_speedup=2.0,           # half2 throughput on Maxwell X1, 472 vs 236 GFLOPS
    xfer_sync_us=15.0,          # CPU<->GPU sync + memcpy launch, ASSUMED
    xfer_bw=10e9,               # effective cudaMemcpy bandwidth on shared LPDDR4, ASSUMED
)

ARCH_MAXWELL_NANO = dict(ARCH)   # first-generation Jetson Nano (kept for reference)
# Jetson ORIN Nano 8GB (GA10B, Ampere) -- target of the project's .cu files.  Values from public specs / memory:
# VERIFY with deviceQuery + `sudo nvpmodel -q` (clock depends on the power mode) and update here.
ARCH.update(n_sm=8, cores=1024, clk_ghz=0.625, max_thr_sm=1536, max_blk_sm=16, regs_sm=65536,
            smem_sm=102400, smem_blk=49152, l2_bytes=2097152,
            dram_bw=68e9 * 0.70,        # LPDDR5, ASSUMED 70% achievable
            xfer_sync_us=506.0, xfer_bw=15e9)   # 506us: CPU<->GPU hand-off cost, FITTED to the measured 5x-slower MNIST partition run

# ----------------------------------------------------------------------------- decision-variable domains
BS_LIST  = [8, 16, 32]                  # tile edge -> threads/block = BS^2 for 2-D kernels
TPB_LIST = [256]  # threads/block for 1-D kernels
U_LIST   = [1, 4]                       # inner-loop unroll
T_LIST   = [1, 6]                                   # CPU threads (only values measured)
REF = dict(BS=16, TPB=256, U=4, prec=0, sfu=0)      # reference GPU config of the measurements (TPB ASSUMED)

# ----------------------------------------------------------------------------- process graph
NODES = ['T_in0', 'F0', 'F1', 'SD', 'TW', 'DB', 'T_in1', 'WU1', 'BU1', 'WU0', 'BU0']
IDX = {n: i for i, n in enumerate(NODES)}
CSV_KEY = {'T_in0': ('transpose_in', 0), 'F0': ('forward', 0), 'F1': ('forward', 1),
           'SD': ('softmax_delta', 1), 'TW': ('transpose_W', 1), 'DB': ('delta_backward', 0),
           'T_in1': ('transpose_in', 1), 'WU1': ('weight_update', 1), 'BU1': ('bias_update', 1),
           'WU0': ('weight_update', 0), 'BU0': ('bias_update', 0)}
ORDER = ['F0', 'F1', 'SD', 'TW', 'DB', 'T_in0', 'T_in1', 'WU1', 'BU1', 'WU0', 'BU0']  # priority on each resource

def edges(B, I, H, O):
    """(src, dst, elements, loop_carried).  Loop-carried = src of previous iteration feeds dst of this one."""
    return [('T_in0', 'WU0', I * B, 0), ('F0', 'F1', B * H, 0), ('F0', 'T_in1', B * H, 0), ('F0', 'DB', B * H, 0),
            ('F1', 'SD', B * O, 0), ('SD', 'DB', B * O, 0), ('SD', 'WU1', B * O, 0), ('SD', 'BU1', B * O, 0),
            ('TW', 'DB', O * H, 0), ('T_in1', 'WU1', H * B, 0), ('DB', 'WU0', B * H, 0), ('DB', 'BU0', B * H, 0),
            ('WU0', 'F0', I * H, 1), ('WU1', 'F1', H * O, 1), ('WU1', 'TW', H * O, 1),
            ('BU0', 'F0', H, 1), ('BU1', 'F1', O, 1)]

def specs(B, I, H, O, act='relu'):
    """node -> (kind, M, N, K, n_transcendental).  Process-graph node weights come from these."""
    tr = B * H if act == 'sigmoid' else 0
    return {'F0': ('gemm', B, H, I, tr), 'F1': ('gemm', B, O, H, 0), 'SD': ('rows', B, 1, O, B * O),
            'TW': ('transp', O, H, 1, 0), 'DB': ('gemm', B, H, O, 0), 'T_in0': ('transp', I, B, 1, 0),
            'T_in1': ('transp', H, B, 1, 0), 'WU1': ('gemm', H, O, B, 0), 'WU0': ('gemm', I, H, B, 0),
            'BU1': ('reduce', O, 1, B, 0), 'BU0': ('reduce', H, 1, B, 0)}

def work(spec, bpe=4):
    kind, M, N, K, _ = spec
    return 2 * M * N * K if kind == 'gemm' else (2 * M * N * bpe if kind == 'transp' else M * K * bpe)

# measured all-GPU epoch times on the Orin Nano (user's sweep): (BS, U) -> ms.  U=1 means 'unroll disabled'.
MEAS_GPU = {'MNIST': {(8,4):171.2,(16,4):127.5,(32,4):147.4,(8,1):204.2,(16,1):165.6,(32,1):181.4},
            'CIFAR': {(8,4):1800.0,(16,4):995.5,(32,4):1425.5,(8,1):2211.0,(16,1):1352.0,(32,1):1780.0}}

# ----------------------------------------------------------------------------- GPU analytical model (W1N / W2N of a GPU node)
def gpu_body_us(spec, BS, TPB, U, prec, sfu, A):
    kind, M, N, K, ntr = spec
    bpe = 2 if prec else 4
    ce = lambda a, b: -(-a // b)
    if kind in ('gemm', 'transp'):
        tpb = BS * BS
        blocks = ce(M, BS) * ce(N, BS)
        util = (M * N) / (ce(M, BS) * BS * ce(N, BS) * BS)               # masked edge threads -> warp divergence
        smem = (2 * BS * BS if kind == 'gemm' else BS * (BS + 1)) * bpe
        loops = ce(K, BS) if kind == 'gemm' else 1
        if kind == 'gemm':
            uniq = bpe * (M * K + K * N + M * N)
            traffic = bpe * (M * K * ce(N, BS) + K * N * ce(M, BS) + M * N)   # tiling reduces re-reads
            ops = 2.0 * M * N * K
        else:
            uniq = traffic = 2 * M * N * bpe
            ops = 2.0 * M * N
        coal = min(1.0, BS * bpe / A['dram_burst'])
        nsync = loops * 2
    else:
        tpb = TPB
        threads = M
        blocks = ce(threads, tpb)
        util = threads / (ce(threads, A['warp']) * A['warp'])
        smem = 0
        uniq = traffic = bpe * M * K * (3 if kind == 'rows' else 1)
        ops = 2.0 * M * K * (2 if kind == 'rows' else 1)
        coal = min(1.0, (M if kind == 'reduce' else 32) * bpe / A['dram_burst'])
        nsync = 0
    ops += ntr * 2.0 * (A['c_sfu'] if sfu else A['c_sw'])
    regs = min(255, A['regs_base'] + A['regs_per_u'] * U)
    if tpb > 1024 or smem > A['smem_blk'] or regs * tpb > A['regs_sm']:
        return None                                               # infeasible: register file / shared-memory partition
    bpsm = min(A['max_blk_sm'], A['max_thr_sm'] // tpb, A['regs_sm'] // (regs * tpb),
               (A['smem_sm'] // smem) if smem else 10 ** 9)
    if bpsm < 1:
        return None
    waves = ce(blocks, bpsm * A['n_sm'])
    wave_eff = blocks / (waves * bpsm * A['n_sm'])                   # grid tail quantisation
    occ_w = min(bpsm, blocks) * ce(tpb, 32)
    ilp = 1 + 0.35 * math.log2(U)
    eff_lat = min(1.0, occ_w * ilp / A['warp_sat'])                  # latency hiding via occupancy + ILP
    eff_mem = min(1.0, occ_w * ilp / (A['warp_sat'] / 2))
    eff_unr = 1.0 / (1.0 + A['loop_ovh'] / U)                        # loop unrolling
    peak = A['cores'] * 2 * A['clk_ghz'] * 1e9 * (A['fp16_speedup'] if prec else 1.0)
    t_c = ops / (peak * eff_lat * eff_unr * wave_eff * util)
    hit = 0.9 * min(1.0, max(0.0, 1 - uniq / A['l2_bytes']))          # L2 reuse of tile re-reads
    dram = uniq + (traffic - uniq) * (1 - hit)
    t_m = dram / (A['dram_bw'] * coal * eff_mem)
    t_s = waves * nsync * A['sync_cycles'] / (A['clk_ghz'] * 1e9)
    return (max(t_c, t_m) + t_s) * 1e6, dict(tpb=tpb, blocks=blocks, regs=regs, smem=smem, bpsm=bpsm, waves=waves, occ=occ_w * 32 / A['max_thr_sm'])

# ----------------------------------------------------------------------------- accuracy model (ASSUMED sensitivities -> calibrate!)
ACC_SENS = {'F0': 0.0010, 'F1': 0.0015, 'SD': 0.0030, 'DB': 0.0010, 'WU0': 0.0060, 'WU1': 0.0060,
            'TW': 0.0, 'T_in0': 0.0, 'T_in1': 0.0, 'BU0': 0.0002, 'BU1': 0.0002}  # abs. accuracy loss if node is FP16
SFU_SENS = 0.0003
DATA = {'MNIST': dict(I=784, H=64, B=100, n=60000, tag='MNIST_B100_H64', acc_k=1.0),
        'CIFAR': dict(I=3072, H=256, B=100, n=50000, tag='CIFAR_B100_H256', acc_k=1.5)}

# ----------------------------------------------------------------------------- problem instance
class Problem:
    def __init__(self, ds, B=None, H=None, arch=None, csv_dir=None, act='relu'):
        d = DATA[ds]; self.ds = ds; self.A = dict(ARCH, **(arch or {}))
        self.B = B or d['B']; self.H = H or d['H']; self.I = d['I']; self.O = 10; self.n = d['n']; self.k_acc = d['acc_k']
        self.iters = self.n // self.B
        nt = pd.read_csv(os.path.join(csv_dir or DATA_DIR, 'node_times.csv'))
        g = nt.groupby(['label', 'device', 'node', 'layer']).avg_us.mean()
        ref_spec = specs(d['B'], d['I'], d['H'], 10, act); new_spec = specs(self.B, self.I, self.H, 10, act)
        self.ref_spec = ref_spec; self.sized = (self.B, self.H) != (d['B'], d['H']); self.spec = new_spec; self.edges = edges(self.B, self.I, self.H, self.O)
        self.cpu = {}
        for T in T_LIST:
            self.cpu[T] = {n: g[(f"{d['tag']}_T{T}", 'cpu') + CSV_KEY[n]] * work(new_spec[n]) / work(ref_spec[n]) for n in NODES}
        gref = {n: g[(f"{d['tag']}_BS16_U4", 'gpu') + CSV_KEY[n]] for n in NODES}
        self.kappa = {}; self.resid = {}
        L = self.A['launch_us']
        for n in NODES:  # per-node calibration so that model == measurement at reference config & reference size
            body, _ = gpu_body_us(ref_spec[n], REF['BS'], REF['TPB'], REF['U'], 0, 0, self.A)
            k = max(0.05, (gref[n] - L) / body)
            # conservative calibration: if the model UNDER-predicts the measurement, keep the unexplained
            # residual as a fixed overhead (does not shrink with FP16/tiling); if it over-predicts, scale down.
            self.kappa[n] = min(1.0, k)
            self.resid[n] = max(0.0, gref[n] - L - body)
        self.gref = gref; self._gc = {}
        mg = MEAS_GPU[ds]; self.fac = {k: v / mg[(16, 4)] for k, v in mg.items()}
        self.acc_ref = {'MNIST': 0.9138, 'CIFAR': 0.4257}[ds]

    def gpu_us(self, n, BS, TPB, U, prec, sfu):
        """GPU node time = measured time at BS16/U4 (reference size), scaled for problem size by the
        analytical model and for (BS, U) by the MEASURED whole-network sweep.  FP16 is not implemented."""
        k = (n, BS, U, sfu)
        if k not in self._gc:
            kind = self.spec[n][0]
            two_d = kind in ('gemm', 'transp')
            ref = gpu_body_us(self.ref_spec[n], REF['BS'], REF['TPB'], REF['U'], 0, 0, self.A)[0]
            new = gpu_body_us(self.spec[n], REF['BS'], REF['TPB'], REF['U'], 0, 0, self.A)[0]
            t = self.gref[n] * (new / ref if self.sized else 1.0)
            if two_d: t *= self.fac[(BS, U)]
            if sfu and n == 'SD': t *= 0.9           # __expf in softmax (small node, ASSUMED 10%)
            self._gc[k] = t
        return self._gc[k]

# ----------------------------------------------------------------------------- solution state
class State:
    __slots__ = ('dev', 'prec', 'BS', 'TPB', 'U', 'T', 'sfu')
    def __init__(s, dev=None, prec=None, BS=16, TPB=256, U=4, T=6, sfu=0):
        s.dev = list(dev or [1] * 11); s.prec = list(prec or [0] * 11); s.BS, s.TPB, s.U, s.T, s.sfu = BS, TPB, U, T, sfu
    def key(s): return (tuple(s.dev), tuple(s.prec), s.BS, s.TPB, s.U, s.T, s.sfu)
    def copy(s): return State(s.dev, s.prec, s.BS, s.TPB, s.U, s.T, s.sfu)

def node_time(P, s, n):
    i = IDX[n]
    if s.dev[i] == 0:
        return P.cpu[s.T][n]
    return P.gpu_us(n, s.BS, s.TPB, s.U, s.prec[i], s.sfu)

def acc_drop(P, s):
    d = sum(ACC_SENS[n] for n in NODES if s.dev[IDX[n]] and s.prec[IDX[n]])
    if s.sfu and (s.dev[IDX['SD']]): d += SFU_SENS
    return d * P.k_acc

def evaluate(P, s, K=4):
    """Steady-state iteration time by list-scheduling K unrolled iterations on {CPU, GPU}; returns metrics."""
    A = P.A; t = {}
    for n in NODES:
        v = node_time(P, s, n)
        if v is None: return None
        t[n] = v
    comm_total = 0.0; nsync = 0
    def ecost(src, elems):
        bpe = 2 if (s.dev[IDX[src]] and s.prec[IDX[src]]) else 4
        return A['xfer_sync_us'] + elems * bpe / A['xfer_bw'] * 1e6
    intra = [(a, b, ecost(a, e), c) for a, b, e, c in P.edges if s.dev[IDX[a]] != s.dev[IDX[b]]]
    comm_iter = sum(c for _, _, c, _ in intra); nsync = len(intra)
    preds = {n: [] for n in NODES}
    for a, b, e, c in P.edges:
        cost = ecost(a, e) if s.dev[IDX[a]] != s.dev[IDX[b]] else 0.0
        preds[b].append((a, c, cost))
    free = [0.0, 0.0]; fin = {}; busy = [0.0, 0.0]
    done = []
    for it in range(K):
        for n in ORDER:
            r = s.dev[IDX[n]]; ready = 0.0
            for a, lc, cost in preds[n]:
                if lc and it == 0: continue
                f = fin[(it - 1 if lc else it, a)]
                ready = max(ready, f + cost)
            st = max(free[r], ready); fin[(it, n)] = st + t[n]; free[r] = fin[(it, n)]
            if it == K - 1: busy[r] += t[n]
        done.append(max(fin[(it, n)] for n in NODES))
    T = done[-1] - done[-2]
    return dict(T=T, comm=comm_iter, nsync=nsync, busy_cpu=busy[0], busy_gpu=busy[1], acc=acc_drop(P, s), t=t)

W = dict(time=1.0, comm=0.10, acc=0.05, pen=20.0)
def cost(P, s, eps, Tref, memo=None):
    k = s.key()
    if memo is not None and k in memo: return memo[k]
    m = evaluate(P, s)
    if m is None: c = (1e9, None)
    else:
        c = (W['time'] * m['T'] / Tref + W['comm'] * m['comm'] / Tref + W['acc'] * m['acc'] / max(eps, 1e-4)
             + W['pen'] * max(0.0, m['acc'] - eps) / max(eps, 1e-4), m)
    if memo is not None: memo[k] = c
    return c

# ----------------------------------------------------------------------------- simulated annealing
def neighbour(s, rng, allow_prec=True):
    n = s.copy(); r = rng.random()
    if r < 0.40:
        i = rng.randrange(11); n.dev[i] ^= 1
    elif r < 0.55 and allow_prec:
        i = rng.choice([j for j in range(11) if s.dev[j]] or [0]); n.prec[i] ^= 1
    elif r < 0.60:
        i = rng.randrange(11); j = rng.randrange(11)                         # swap two placements
        n.dev[i], n.dev[j] = n.dev[j], n.dev[i]
    else:
        p = rng.choice(['BS', 'TPB', 'U', 'T', 'sfu'])
        if p == 'T': n.T = rng.choice(T_LIST)
        elif p == 'sfu': n.sfu ^= 1
        else:
            L = {'BS': BS_LIST, 'TPB': TPB_LIST, 'U': U_LIST}[p]; k = L.index(getattr(s, p))
            setattr(n, p, L[min(len(L) - 1, max(0, k + rng.choice([-1, 1])))])
    return n

def anneal(P, eps=0.01, iters=4000, restarts=5, T0=0.25, alpha=None, seed=0, allow_prec=False):
    start = State()
    Tref = evaluate(P, start)['T']                      # all-GPU reference
    memo = {}; best = None; hist = []
    alpha = alpha or (0.001 / T0) ** (1.0 / iters)
    for r in range(restarts):
        rng = random.Random(seed * 1000 + r)
        cur = start.copy() if r == 0 else State(dev=[rng.randint(0, 1) for _ in range(11)], prec=[0] * 11,
              BS=rng.choice(BS_LIST), TPB=rng.choice(TPB_LIST), U=rng.choice(U_LIST), T=rng.choice(T_LIST), sfu=0)
        cc, cm = cost(P, cur, eps, Tref, memo); T = T0
        for i in range(iters):
            nb = neighbour(cur, rng, allow_prec); nc, nm = cost(P, nb, eps, Tref, memo)
            if nc <= cc or rng.random() < math.exp(-(nc - cc) / T):
                cur, cc, cm = nb, nc, nm
            if best is None or cc < best[1]:
                best = (cur.copy(), cc, cm)
            T *= alpha
            if r == 0 and i % 100 == 0: hist.append((i, cc, best[1]))
    return best, Tref, hist
