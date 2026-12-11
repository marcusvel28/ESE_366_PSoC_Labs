#!/bin/bash
# Project 3 experiment runner (Jetson Orin Nano)
#
#   ./run_experiments.sh            run everything (about 20-30 min)
#   ./run_experiments.sh base       only one group: base | sizes | precision | arch | pm25
#
# Builds each configuration, runs it IMMEDIATELY, then moves on, so no binary is deleted
# before it runs. Output:
#   logs/<config>.log   full program output
#   totals.csv          config,binary,epochs,mean_train_ms,final_acc   (Activities 5-8)
#   node_times.csv      per-node times from the PROFILE=1 runs        (cost-function data)
#
# mean_train_ms averages epochs 2..N (epoch 1 includes warm-up).
# Timing sweeps run EPOCHS=3 to save time; the *_acc configs run the full default epochs,
# because accuracy needs full training (Activity 7).
#
# For stable timings first run:  sudo nvpmodel -m 0 && sudo jetson_clocks

set -e
cd "$(dirname "$0")"
touch Makefile *.cu *.cuh *.cpp          # clears the "modification time in the future" warning
mkdir -p logs
[ -f totals.csv ] || echo "config,binary,epochs,mean_train_ms,final_acc" > totals.csv

SWEEP_EPOCHS=3
GROUP=${1:-all}

# run_cfg <config-name> "<binaries>" [make variables...]
run_cfg () {
    local tag=$1 bins=$2; shift 2
    echo "=== $tag : $bins : $*"
    make -s clean
    make -s "$@" $bins
    : > "logs/$tag.log"
    for b in $bins; do
        echo "--- $b" | tee -a "logs/$tag.log"
        ./"$b" 2>&1 | tee "logs/$tag.$b.tmp" >> "logs/$tag.log"
        awk -v cfg="$tag" -v bin="$b" '
            /^Epoch/ { split($2, e, "/"); n = e[1];
                       for (i = 1; i <= NF; i++) { if ($i == "accuracy") acc = $(i+1);
                                                   if ($i == "time")     t[n] = $(i+1) } }
            END { s = 0; c = 0;
                  for (k = (n > 1 ? 2 : 1); k <= n; k++) { s += t[k]; c++ }
                  if (c) printf "%s,%s,%d,%.1f,%s\n", cfg, bin, n, s / c, acc }
        ' "logs/$tag.$b.tmp" | tee -a totals.csv
        rm -f "logs/$tag.$b.tmp"
    done
}

ALL_FAST="gpu_mnist gpu_cifar cpu_mnist_omp cpu_cifar_omp"

# ---- Activity 5: baseline GPU vs CPU (plain = true totals, profile = node times) ----
if [[ $GROUP == all || $GROUP == base ]]; then
    run_cfg base       "gpu_mnist gpu_cifar cpu_mnist cpu_mnist_omp cpu_cifar cpu_cifar_omp" EPOCHS=$SWEEP_EPOCHS
    run_cfg base_prof  "$ALL_FAST" EPOCHS=$SWEEP_EPOCHS PROFILE=1
    run_cfg base_acc   "gpu_mnist gpu_cifar"                                   # full epochs
fi

# ---- Activity 6: matrix sizes (hidden width and batch size) ----------------------
if [[ $GROUP == all || $GROUP == sizes ]]; then
    for h in 32 128 256 512; do
        run_cfg size_H$h "$ALL_FAST" EPOCHS=$SWEEP_EPOCHS HIDDEN=$h
    done
    for b in 50 200 500; do                       # must divide 60000, 50000 and 10000
        run_cfg size_B$b "$ALL_FAST" EPOCHS=$SWEEP_EPOCHS BATCH=$b
    done
fi

# ---- Activity 7: precision (SFU intrinsics / fast-math) ---------------------------
if [[ $GROUP == all || $GROUP == precision ]]; then
    run_cfg fast       "$ALL_FAST" EPOCHS=$SWEEP_EPOCHS FAST=1
    run_cfg fast_prof  "gpu_mnist gpu_cifar" EPOCHS=$SWEEP_EPOCHS FAST=1 PROFILE=1
    run_cfg fast_acc   "gpu_mnist gpu_cifar" FAST=1                         # full epochs
fi

# ---- Architecture parameters (inputs for the cost model / SA) ---------------------
if [[ $GROUP == all || $GROUP == arch ]]; then
    for bs in 8 32; do
        run_cfg arch_BS$bs "gpu_mnist gpu_cifar" EPOCHS=$SWEEP_EPOCHS BS=$bs PROFILE=1
    done
    for u in 1 8 16; do
        run_cfg arch_U$u "gpu_mnist gpu_cifar" EPOCHS=$SWEEP_EPOCHS UNROLL=$u PROFILE=1
    done
fi

# ---- Activity 8: every parameter at -25% / +25% of the base values ----------------
#   BLOCK_SIZE 16 -> 12 / 20   (non-power-of-two tiles: partially filled warps)
#   UNROLL     4  -> 3 / 5
#   HIDDEN     MNIST 64 -> 48 / 80,  CIFAR 256 -> 192 / 320
#   BATCH      100 -> 80 / 125 (-20% / +25%; 75 does not divide 10000)
if [[ $GROUP == all || $GROUP == pm25 ]]; then
    run_cfg pm25_BS12   "gpu_mnist gpu_cifar" EPOCHS=$SWEEP_EPOCHS BS=12
    run_cfg pm25_BS20   "gpu_mnist gpu_cifar" EPOCHS=$SWEEP_EPOCHS BS=20
    run_cfg pm25_U3     "gpu_mnist gpu_cifar" EPOCHS=$SWEEP_EPOCHS UNROLL=3
    run_cfg pm25_U5     "gpu_mnist gpu_cifar" EPOCHS=$SWEEP_EPOCHS UNROLL=5
    run_cfg pm25_H48    "gpu_mnist cpu_mnist_omp" EPOCHS=$SWEEP_EPOCHS HIDDEN=48
    run_cfg pm25_H80    "gpu_mnist cpu_mnist_omp" EPOCHS=$SWEEP_EPOCHS HIDDEN=80
    run_cfg pm25_H192   "gpu_cifar cpu_cifar_omp" EPOCHS=$SWEEP_EPOCHS HIDDEN=192
    run_cfg pm25_H320   "gpu_cifar cpu_cifar_omp" EPOCHS=$SWEEP_EPOCHS HIDDEN=320
    run_cfg pm25_B80    "$ALL_FAST" EPOCHS=$SWEEP_EPOCHS BATCH=80
    run_cfg pm25_B125   "$ALL_FAST" EPOCHS=$SWEEP_EPOCHS BATCH=125
fi

echo "done -> totals.csv, node_times.csv, logs/"
