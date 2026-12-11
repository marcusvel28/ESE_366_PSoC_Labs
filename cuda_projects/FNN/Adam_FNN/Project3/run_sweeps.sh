#!/bin/bash
# Activities 6, 7 and 8 sweeps.  For every variant it builds BOTH the baseline (no CPU nodes) and the SA partition
# (CPU = TW, BU1, BU0), runs them, and appends  dataset,variant,flags,base_ms,sa_ms,base_acc,sa_acc  to results_sweeps.csv.
# Epoch count is cut to 5 to keep it short; times are the mean over epochs 2..5.   Usage: ./run_sweeps.sh
SRC="matrix_operations.cu neural_network.cu node_timing.cu"
OPT="-O3 -arch=sm_87 -Xcompiler -fopenmp -DCPU_THREADS=1 -DEPOCHS=5"
SA="-DCPU_TW -DCPU_BU1 -DCPU_BU0"
echo "dataset,variant,flags,base_ms,sa_ms,base_acc,sa_acc" > results_sweeps.csv
stat() { awk '/train time/ {n++; if (n>1) {s+=$(NF-1); c++}} END {printf "%.1f", s/c}'; }
accf() { awk '/test accuracy/ {a=$7} END {print a}'; }
run() {   # dataset variant flags
  ds=$1; var=$2; fl="$3"; l=$(echo $ds | tr 'A-Z' 'a-z')
  nvcc $OPT $fl main_$ds.cu $SRC -o /tmp/sw_base_$l 2>/dev/null
  nvcc $OPT $fl $SA main_$ds.cu $SRC -o /tmp/sw_sa_$l 2>/dev/null
  b=$(/tmp/sw_base_$l); s=$(/tmp/sw_sa_$l)
  echo "$ds,$var,\"$fl\",$(echo "$b" | stat),$(echo "$s" | stat),$(echo "$b" | accf),$(echo "$s" | accf)" | tee -a results_sweeps.csv
}
for ds in MNIST CIFAR; do
  if [ $ds = MNIST ]; then H0=64; Hs="32 128"; else H0=256; Hs="128 512"; fi
  # nominal
  run $ds nominal "-DBLOCK_SIZE=16 -DUNROLL=4"
  # Activity 8: +/-25% of the Activity-2 parameters (tile 16 -> 12/20, threads_1D 256 -> 192/320, unroll 4 -> 3/5)
  for bs in 12 20; do run $ds "tile_$bs" "-DBLOCK_SIZE=$bs -DUNROLL=4"; done
  for t in 192 320; do run $ds "threads1d_$t" "-DBLOCK_SIZE=16 -DUNROLL=4 -DTHREADS_1D=$t"; done
  for u in 3 5; do run $ds "unroll_$u" "-DBLOCK_SIZE=16 -DUNROLL=$u"; done
  # Activity 6: matrix sizes (hidden width and batch size)
  for h in $Hs; do run $ds "hidden_$h" "-DBLOCK_SIZE=16 -DUNROLL=4 -DHIDDEN=$h"; done
  for b in 50 200; do run $ds "batch_$b" "-DBLOCK_SIZE=16 -DUNROLL=4 -DBATCH=$b"; done
  # Activity 7: the only precision knob that exists in the code: special-function-unit exp/log (__expf/__logf)
  run $ds "fast_math" "-DBLOCK_SIZE=16 -DUNROLL=4 -DFAST_MATH"
done
