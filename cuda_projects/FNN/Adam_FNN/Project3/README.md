# Project 3 – HW/SW partitioning of the CUDA FNN (Jetson Nano)

Run: `python3 run_experiments.py` (~2 min). Files: `hwsw.py` (PG, cost model, SA), `run_experiments.py`, `results_*.csv`, `best_config.json`.

## Process graph (one training iteration = 11 nodes, 17 edges)
Nodes: T_in0, F0, F1, SD, TW, DB, T_in1, WU1, BU1, WU0, BU0 (names = your node_times.csv entries).
Edges carry activations/deltas inside an iteration and weights/biases across iterations (loop-carried: WU0→F0, WU1→F1, WU1→TW, BU→F).
A cross-device edge costs `xfer_sync_us + bytes/xfer_bw`.

## Weights
* W1N (node time): CPU = measured (1T / 6T), scaled by work for other sizes. GPU = analytical Nano model calibrated per node to the measured BS16/U4 time.
* W2N (node resources): registers/thread (24+4U), shared memory/block, occupancy, blocks/grid, waves.
* W1E (edge time) = sync + bytes/BW.  W2E (edge sync count) = number of cross-device edges, reported as `n_syncs`.

## Cost function  (minimised by SA)
C = 1.0·T_iter/T_ref + 0.10·T_comm/T_ref + 0.05·ΔAcc/ε + 20·max(0, ΔAcc−ε)/ε
T_iter = steady-state makespan from list-scheduling 4 unrolled iterations on {CPU, GPU} (captures CPU/GPU parallelism).
GPU model terms: roofline max(compute, DRAM) + __syncthreads cost; occupancy-limited latency hiding (+ILP from unroll);
register-file and shared-memory partition limits (infeasible → rejected); wave/tail quantisation (blocks per grid);
warp-divergence/edge-tile utilisation; L2 reuse; coalescing vs tile width; loop-unroll overhead; SFU (__expf) vs software expf; FP16 (2x throughput, half bytes).

## Decision variables
CPU/GPU per node (11), FP32/FP16 per GPU node (11), tile BS∈{8..32} (threads/block=BS²), 1-D threads/block, unroll, CPU threads {1,6}, SFU on/off.

## ASSUMED (not in your data) – calibrate before trusting absolute numbers
ACC_SENS (accuracy loss per FP16 node), transfer sync/BW, DRAM efficiency, regs/thread vs unroll, warp_sat, 1-D reference threads/block (256),
hidden activation (relu). Model underestimates are kept as a fixed residual (conservative).

## How to run
    pip install pandas
    python3 run_experiments.py            # needs node_times.csv + totals.csv in this folder (copied here)
    python3 run_experiments.py /path/to/csv_folder   # or point it at another folder
Takes ~2 min, prints results tables, and rewrites results_*.csv and best_config.json.

## Paper-faithful version (use this one for the report)
`hwsw_paper.py` = process graph + W1N/W2N/W1E/W2E + the paper's cost function + the paper's SA (TI, TL, alpha, frozen after 3
temperatures, improved move). `python3 run_paper_experiments.py` writes `paper_*.csv` and `paper_best_config.json`.
`hwsw.py` / `run_experiments.py` are the earlier time-predictor model (superseded; keep only as a comparison).
DESIGNER values (not measurements): Q1..Q4, M_CL/M_U/M_P/M_SO, K_SO per kind, Lim1, nodes with no CPU implementation.

## Memory-level partition
`python3 run_memory_experiments.py` -> paper_mem_results.csv, paper_mem_sizes.csv, paper_mem_sensitivity.csv.
Same paper cost function + SA; nodes are kernel operands, ON = staged in shared memory, OFF = left to global memory / L1 / L2.
Traffic figures are analytical upper bounds (no cache hit-rate model). Analysis only: no CUDA switch consumes this result,
except BLOCK_SIZE / UNROLL which already exist.
