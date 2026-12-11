"""
HW/SW partitioning of the CUDA FNN training step, following Eles, Peng, Kuchcinski, Doboli (1996):
  * process graph (11 nodes / 17 edges)  * node weights W1N, W2N  * edge weights W1E, W2E
  * cost function C = Q1*sum_cut(W1E) + Q2*avg_HW(sum W2E / W1N) - Q3*(avg_HW W2N - avg_SW W2N)
  * simulated annealing: TI, TL, alpha, 'frozen after 3 temperatures without acceptance', improved move (p=0.75)
HW = GPU, SW = CPU.  Jetson-specific adaptation (Activity 2/3): K_P is scaled by launched-thread occupancy and edge-tile
utilisation (warp divergence), per-node GPU feasibility (shared memory / registers) is a hardware constraint, and a
4th term Q4 charges the architecture parameters (tile BS, unroll U) with the MEASURED all-GPU epoch times.
Designer-chosen values (M*, Q*, kind weights, K_SO) are marked DESIGNER; they are not measurements.
"""
import math, random, itertools, sys, os
sys.argv_backup = sys.argv; sys.argv = sys.argv[:1]
from hwsw import specs, edges, NODES, IDX, DATA, MEAS_GPU, ARCH          # reuse PG structure + Orin spec + measured sweep
sys.argv = sys.argv_backup

BS_LIST, U_LIST = [8, 16, 32], [1, 4]
KIND_OPS = {'gemm': 4, 'transp': 3, 'rows': 7, 'reduce': 3}               # distinct op kinds (ld/mul/add/st/sync, ...)
K_SO_KIND = {'gemm': 0.0, 'transp': 0.0, 'rows': 0.25, 'reduce': 1.0}     # DESIGNER: share of ops badly suited to the GPU
                                                                          # (atomics/exp in softmax; serial column loop in bias update)
NO_CPU_CODE = ['F0', 'F1', 'SD', 'DB', 'WU0']        # DESIGNER: no CPU implementation exists; measured CPU time is 3-30x the GPU time
DEFAULT = dict(Lim1=0.5, Q1=1.0, Q2=1.0, Q3=1.0, Q4=1.0, M_CL=1.0, M_U=0.25, M_P=1.0, M_SO=1.0,   # DESIGNER
               TI=0.5, TL=75, alpha=0.95, p_improved=0.75, p_param=0.2)               # paper's 20-node IM schedule shape

class Graph:
    def __init__(self, ds, B=None, H=None, cap_scale=1.0):
        d = DATA[ds]; self.ds = ds
        self.B = B or d['B']; self.H = H or d['H']; self.I = d['I']; self.O = 10
        self.iters = d['n'] // self.B                                         # N_act = CI of every channel per epoch
        sp = specs(self.B, self.I, self.H, self.O)
        self.cap = ARCH['n_sm'] * ARCH['max_thr_sm'] * cap_scale             # resident threads on the Orin
        self.sp = sp
        st = {}
        for n in NODES:
            kind, M, N, K, _ = sp[n]
            if kind == 'gemm':   nr, lp, thr = 2 * M * N * K, K, M * N
            elif kind == 'transp': nr, lp, thr = 2 * M * N, 2, M * N
            elif kind == 'rows': nr, lp, thr = 8 * M * K, 3 * K, M
            else:                nr, lp, thr = M * K, K, M
            st[n] = dict(kind=kind, nr=nr, CL=nr * self.iters, KU=nr / KIND_OPS[kind], KP=nr / lp, KSO=K_SO_KIND[kind], thr=thr, M=M, N=N)
        tot = sum(s['CL'] for s in st.values()); mku = max(s['KU'] for s in st.values()); mkp = max(s['KP'] for s in st.values())
        mean_cl = tot / len(st)
        for s in st.values():
            s['W1N'] = s['CL']; s['w1n_rel'] = s['CL'] / mean_cl; s['KCL'] = s['CL'] / tot; s['KUn'] = s['KU'] / mku; s['KPn'] = s['KP'] / mkp
        self.st = st
        # edges: W1E = width(bits) x CI, W2E = CI (CI = sends per epoch = iterations)
        self.E = [(a, b, 32 * e * self.iters, self.iters) for a, b, e, _ in edges(self.B, self.I, self.H, self.O)]
        self.W1E_tot = sum(e[2] for e in self.E)
        self.deg = {n: sum(1 for a, b, *_ in self.E if n in (a, b)) for n in NODES}
        self.nbr = {n: sorted({b if a == n else a for a, b, *_ in self.E if n in (a, b)}) for n in NODES}
        self.rcl_gpu_kernels = {n: st[n]['KCL'] for n in NODES}
        self.t_best = {k: min(v.values()) for k, v in MEAS_GPU.items()}
        self.free = list(range(11))

    def kpeff(self, n, BS):                    # Jetson adaptation of the potential-parallelism coefficient
        s = self.st[n]; ce = lambda a, b: -(-a // b)
        if s['kind'] in ('gemm', 'transp'):
            launched = ce(s['M'], BS) * ce(s['N'], BS) * BS * BS; util = s['M'] * s['N'] / launched
        else:
            launched = ce(s['M'], 256) * 256; util = s['M'] / launched      # 1-D kernels, 256 threads/block
        return s['KPn'] * min(1.0, launched / self.cap) * util

    def W2N(self, n, BS, p):
        s = self.st[n]
        return p['M_CL'] * s['KCL'] + p['M_U'] * s['KUn'] + p['M_P'] * self.kpeff(n, BS) - p['M_SO'] * s['KSO']

    def feasible_hw(self, n, BS, U):           # hardware constraint: shared memory per block and register file partition
        s = self.st[n]; tpb = BS * BS if s['kind'] in ('gemm', 'transp') else 256
        smem = (2 * BS * BS * 4 if s['kind'] == 'gemm' else BS * (BS + 1) * 4 if s['kind'] == 'transp' else 0)
        regs = 24 + 4 * U
        return tpb <= 1024 and smem <= 49152 and regs * tpb <= 65536

def fixed_hw(G, p, BS=16):
    f = set(NO_CPU_CODE)
    f |= {n for n in NODES if G.W2N(n, BS, p) >= p['Lim1']}                      # paper: W2N >= Lim1  =>  hardware
    return f

class State:
    __slots__ = ('hw', 'BS', 'U')
    def __init__(s, hw=None, BS=16, U=4): s.hw = list(hw or [1] * 11); s.BS = BS; s.U = U
    def key(s): return (tuple(s.hw), s.BS, s.U)
    def copy(s): return State(s.hw, s.BS, s.U)

def cost(G, s, p, parts=False):
    HW = [n for i, n in enumerate(NODES) if s.hw[i]]; SW = [n for i, n in enumerate(NODES) if not s.hw[i]]
    if any(not G.feasible_hw(n, s.BS, s.U) for n in HW): return (1e9, None) if parts else 1e9
    w2n = {n: G.W2N(n, s.BS, p) for n in NODES}
    rng = max(w2n.values()) - min(w2n.values()) or 1.0
    cut = sum(e[2] for e in G.E if (s.hw[IDX[e[0]]] != s.hw[IDX[e[1]]]))
    t1 = cut / G.W1E_tot                                                      # communication between partitions
    allhw = sum(G.deg[n] / G.st[n]['w1n_rel'] for n in NODES) / len(NODES)
    t2 = (sum(G.deg[n] / G.st[n]['w1n_rel'] for n in HW) / len(HW) / allhw) if HW else 0.0   # interaction / load of HW nodes
    avg = lambda L: sum(w2n[n] for n in L) / len(L) if L else 0.0
    t3 = (avg(HW) - avg(SW)) / rng                                            # weight separation
    meas = MEAS_GPU[G.ds]
    t4 = sum(G.st[n]['KCL'] for n in HW if G.st[n]['kind'] in ('gemm', 'transp')) * (meas[(s.BS, s.U)] / G.t_best[G.ds] - 1.0)
    c = p['Q1'] * t1 + p['Q2'] * t2 - p['Q3'] * t3 + p['Q4'] * t4
    return (c, dict(t1=t1, t2=t2, t3=t3, t4=t4)) if parts else c

def neighbour(G, s, rng, p):
    n = s.copy()
    if rng.random() < p['p_param']:
        if rng.random() < 0.5: n.BS = rng.choice([b for b in BS_LIST if b != s.BS])
        else: n.U = rng.choice([u for u in U_LIST if u != s.U])
        return n
    k = rng.choice(G.free); n.hw[k] ^= 1                                      # simple move (preassigned nodes never move)
    return n

def neighbour_improved(G, s, rng, p, c_now):
    n = neighbour(G, s, rng, p)
    if n.hw == s.hw: return n                                                 # parameter move
    k = next(i for i in range(11) if n.hw[i] != s.hw[i])
    if rng.random() >= p['p_improved']: return n                              # Step 4: single node move
    for nb in G.nbr[NODES[k]]:                                                # Step 5: also move direct neighbours in the
        j = IDX[nb]                                                           # same partition if that does not worsen C
        if s.hw[j] == s.hw[k] and j in G.free:                                # preassigned nodes never move
            t = n.copy(); t.hw[j] ^= 1
            if cost(G, t, p) <= cost(G, n, p): n = t
    return n

def anneal(G, p=None, seed=0, improved=True, start=None):
    p = dict(DEFAULT, **(p or {})); rng = random.Random(seed)
    G.free = [IDX[n] for n in NODES if n not in fixed_hw(G, p)]
    cur = (start or State()).copy(); cc = cost(G, cur, p); best = (cur.copy(), cc); T = p['TI']; frozen = 0; log = []
    while frozen < 3 and T > 1e-6:                                            # frozen: 3 temperatures with no acceptance
        acc = 0
        for _ in range(p['TL']):
            nb = neighbour_improved(G, cur, rng, p, cc) if improved else neighbour(G, cur, rng, p)
            nc = cost(G, nb, p); d = nc - cc
            if d <= 0 or rng.random() < math.exp(-d / T):
                if nb.key() != cur.key(): acc += 1
                cur, cc = nb, nc
                if cc < best[1]: best = (cur.copy(), cc)
        log.append((T, cc, best[1])); frozen = frozen + 1 if acc == 0 else 0; T *= p['alpha']
    return best, log

def exhaustive(G, p=None):
    p = dict(DEFAULT, **(p or {})); b = None; fx = fixed_hw(G, p)
    for bits in itertools.product([0, 1], repeat=11):
        if any(not bits[IDX[n]] for n in fx): continue
        for BS in BS_LIST:
            for U in U_LIST:
                c = cost(G, State(bits, BS, U), p)
                if b is None or c < b[1]: b = (State(bits, BS, U), c)
    return b

def describe(s): return ' '.join(f"{n}:{'GPU' if s.hw[i] else 'CPU'}" for i, n in enumerate(NODES))
def cpu_flags(s):
    m = {'T_in0': 'CPU_TIN0', 'TW': 'CPU_TW', 'T_in1': 'CPU_TIN1', 'WU1': 'CPU_WU1', 'BU0': 'CPU_BU0', 'BU1': 'CPU_BU1'}
    bad = [n for i, n in enumerate(NODES) if not s.hw[i] and n not in m]
    return ' '.join('-D' + m[n] for i, n in enumerate(NODES) if not s.hw[i] and n in m), bad


# =====================================================================================================================
# MEMORY-LEVEL PARTITION (same paper cost function, different meaning of the two sets)
#   nodes  = operands of the shared-memory-capable kernels (A and B of every matmul, the tile of every transpose)
#   ON set = operand is staged in SHARED MEMORY      OFF set = operand is read from global memory through L1/L2
# L1/L2 are hardware-managed, so they are not assigned to; "OFF" means "left to the cache hierarchy".
# Accumulators (C) stay in registers and are not candidates; 1-D kernels (softmax, bias) have no staging decision.
# Model quantities are analytical (no cache hit-rate model): traffic numbers are UPPER BOUNDS on global/L1 requests.
# =====================================================================================================================
MEM_DEFAULT = dict(Q1=1.0, Q2=1.0, Q3=1.0, Q4=1.0, M_CL=1.0, M_U=0.5, M_P=1.0, M_SO=0.5,            # DESIGNER
                   TI=0.5, TL=75, alpha=0.95, p_improved=0.75, p_param=0.2)
SECTOR_AMPLIFICATION = 8      # uncoalesced (strided) 4-byte stores touch 32 B sectors: 8x the bytes of a coalesced warp store

class MemGraph:
    def __init__(self, ds, B=None, H=None):
        G = Graph(ds, B, H); self.G = G; self.ds = ds; self.iters = G.iters
        self.ops = []                                              # (name, node, role)
        for n in ['F0', 'F1', 'DB', 'WU1', 'WU0']: self.ops += [(n + '.A', n, 'A'), (n + '.B', n, 'B')]
        for n in ['T_in0', 'T_in1', 'TW']: self.ops += [(n + '.t', n, 'T')]
        self.idx = {o[0]: i for i, o in enumerate(self.ops)}; self.n = len(self.ops)
        # edges between operands: same kernel (shared barrier) and producer->consumer through a global array
        ce = lambda a, b: -(-a // b)
        self.edges = []
        for nd in ['F0', 'F1', 'DB', 'WU1', 'WU0']:
            self.edges.append((nd + '.A', nd + '.B', 'kernel', nd))
        for a, b in [('T_in0.t', 'WU0.A'), ('T_in1.t', 'WU1.A'), ('TW.t', 'DB.B')]:
            self.edges.append((a, b, 'array', None))
        self.nbr = {o[0]: [] for o in self.ops}
        for a, b, *_ in self.edges: self.nbr[a].append(b); self.nbr[b].append(a)
        self.t_best = {k: min(v.values()) for k, v in MEAS_GPU.items()}

    def stats(self, i, BS):
        name, nd, role = self.ops[i]; kind, M, N, K, _ = self.G.sp[nd]; it = self.iters; ce = lambda a, b: -(-a // b)
        if role == 'A':   uniq, acc, stg, reuse = M * K, M * N * K, M * K * ce(N, BS), min(BS, N)
        elif role == 'B': uniq, acc, stg, reuse = K * N, M * N * K, K * N * ce(M, BS), min(BS, M)
        else:             uniq, acc, stg, reuse = M * N, 2 * M * N, 2 * M * N, 1
        unst = acc * (SECTOR_AMPLIFICATION if role == 'T' else 1)       # element requests to global/L1 if not staged
        smem = (BS * (BS + 1) if role == 'T' else BS * BS) * 4          # bytes of shared memory this operand needs per block
        return dict(acc=acc * it, uniq=uniq, stg_bytes=stg * 4 * it, unst_bytes=unst * 4 * it, reuse=reuse,
                    irreg=1.0 if role == 'T' else 0.0, smem=smem, K=K, kind=kind)

    def weights(self, BS, p):
        key = (BS, tuple(sorted(p.items())))
        if not hasattr(self, '_wc'): self._wc = {}
        if key not in self._wc: self._wc[key] = self._weights(BS, p)
        return self._wc[key]

    def _weights(self, BS, p):
        st = [self.stats(i, BS) for i in range(self.n)]; tot = sum(s['acc'] for s in st); mean = tot / self.n
        for s in st:
            s['KCL'] = s['acc'] / tot; s['w1n_rel'] = s['acc'] / mean; s['KP'] = s['reuse'] / max(BS_LIST)
            s['KSO'] = 1.0 / max(1.0, s['acc'] / (s['uniq'] * self.iters))      # streaming operands (little reuse) suit global memory
            s['W2N'] = p['M_CL'] * s['KCL'] + p['M_U'] * s['irreg'] + p['M_P'] * s['KP'] - p['M_SO'] * s['KSO']
        return st

    def edge_weights(self, st, BS):
        if not hasattr(self, '_ec'): self._ec = {}
        if BS not in self._ec: self._ec[BS] = self._edge_weights(st, BS)
        return self._ec[BS]

    def _edge_weights(self, st, BS):
        out = []; ce = lambda a, b: -(-a // b)
        for a, b, kind, nd in self.edges:
            ia, ib = self.idx[a], self.idx[b]
            if kind == 'kernel': w1 = 8 * (st[ia]['stg_bytes'] + st[ib]['stg_bytes']) / 2; w2 = 2 * ce(st[ia]['K'], BS) * self.iters
            else:                w1 = 8 * st[ia]['stg_bytes'] / 2;  w2 = self.iters
            out.append((ia, ib, w1, w2))
        return out

def mem_cost(M, bits, BS, U, p, parts=False):
    st = M.weights(BS, p); ew = M.edge_weights(st, BS); ON = [i for i in range(M.n) if bits[i]]; OFF = [i for i in range(M.n) if not bits[i]]
    for nd in ['F0', 'F1', 'DB', 'WU1', 'WU0', 'T_in0', 'T_in1', 'TW']:        # capacity constraint: staged bytes per block
        if sum(st[i]['smem'] for i in ON if M.ops[i][1] == nd) > ARCH['smem_blk']: return (1e9, None) if parts else 1e9
    t1 = sum(w1 for a, b, w1, w2 in ew if bits[a] != bits[b]) / sum(w1 for _, _, w1, _ in ew)
    deg = [sum(w2 for a, b, w1, w2 in ew if i in (a, b)) / st[i]['w1n_rel'] for i in range(M.n)]
    t2 = (sum(deg[i] for i in ON) / len(ON) / (sum(deg) / M.n)) if ON else 0.0
    rng = (max(s['W2N'] for s in st) - min(s['W2N'] for s in st)) or 1.0
    avg = lambda L: sum(st[i]['W2N'] for i in L) / len(L) if L else 0.0
    t3 = (avg(ON) - avg(OFF)) / rng
    t4 = sum(st[i]['KCL'] for i in ON) * (MEAS_GPU[M.ds][(BS, U)] / M.t_best[M.ds] - 1.0)
    c = p['Q1'] * t1 + p['Q2'] * t2 - p['Q3'] * t3 + p['Q4'] * t4
    return (c, dict(t1=t1, t2=t2, t3=t3, t4=t4)) if parts else c

def mem_anneal(M, p=None, seed=0, improved=True):
    p = dict(MEM_DEFAULT, **(p or {})); rng = random.Random(seed)
    cur = ([1] * M.n, 16, 4); cc = mem_cost(M, *cur, p); best = (cur, cc); T = p['TI']; frozen = 0
    while frozen < 3 and T > 1e-6:
        acc = 0
        for _ in range(p['TL']):
            bits, BS, U = list(cur[0]), cur[1], cur[2]
            if rng.random() < p['p_param']:
                if rng.random() < 0.5: BS = rng.choice([b for b in BS_LIST if b != BS])
                else: U = rng.choice([u for u in U_LIST if u != U])
            else:
                k = rng.randrange(M.n); bits[k] ^= 1
                if improved and rng.random() < p['p_improved']:
                    for nb in M.nbr[M.ops[k][0]]:
                        j = M.idx[nb]
                        if cur[0][j] == cur[0][k]:
                            t = list(bits); t[j] ^= 1
                            if mem_cost(M, t, BS, U, p) <= mem_cost(M, bits, BS, U, p): bits = t
            nb = (bits, BS, U); nc = mem_cost(M, *nb, p); d = nc - cc
            if d <= 0 or rng.random() < math.exp(-d / T):
                if nb != cur: acc += 1
                cur, cc = nb, nc
                if cc < best[1]: best = (cur, cc)
        frozen = frozen + 1 if acc == 0 else 0; T *= p['alpha']
    return best

def mem_exhaustive(M, p=None):
    p = dict(MEM_DEFAULT, **(p or {})); b = None
    for bits in itertools.product([0, 1], repeat=M.n):
        for BS in BS_LIST:
            for U in U_LIST:
                c = mem_cost(M, list(bits), BS, U, p)
                if b is None or c < b[1]: b = ((list(bits), BS, U), c)
    return b

def mem_report(M, sol):
    bits, BS, U = sol; st = M.weights(BS, MEM_DEFAULT)
    stg = sum(s['stg_bytes'] if bits[i] else s['unst_bytes'] for i, s in enumerate(st))
    allu = sum(s['unst_bytes'] for s in st); alls = sum(s['stg_bytes'] for s in st)
    blk = max(sum(st[i]['smem'] for i in range(M.n) if bits[i] and M.ops[i][1] == nd) for nd in ['F0', 'F1', 'DB', 'WU1', 'WU0', 'T_in0', 'T_in1', 'TW'])
    return dict(on_chip=' '.join(M.ops[i][0] for i in range(M.n) if bits[i]), off_chip=' '.join(M.ops[i][0] for i in range(M.n) if not bits[i]),
                BS=BS, U=U, smem_bytes_per_block=blk, smem_bytes_per_thread=round(blk / (BS * BS), 2), blocks_per_SM_by_smem=ARCH['smem_sm'] // max(blk, 1),
                modelled_load_MB_per_epoch=round(stg / 1e6, 1), all_unstaged_MB=round(allu / 1e6, 1), all_staged_MB=round(alls / 1e6, 1))
