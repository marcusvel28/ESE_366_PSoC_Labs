#!/bin/bash
# One command: build everything, run every binary, print a table of mean epoch time (epochs 2..N) and final accuracy.
# Usage (on the Orin Nano, in this folder with data/ present):  ./run_all.sh
set -e
./build.sh
printf "%-14s %14s %14s\n" binary "mean_ms(2..N)" final_acc | tee results_measured.txt
for ds in mnist cifar; do
  for v in base sa first; do
    out=$(./${v}_${ds} | tee log_${v}_${ds}.txt)
    mean=$(echo "$out" | awk '/train time/ {n++; if (n>1) {s+=$(NF-1); c++}} END {printf "%.1f", s/c}')
    acc=$(echo "$out"  | awk '/test accuracy/ {a=$7} END {print a}')
    printf "%-14s %14s %14s\n" ${v}_${ds} $mean $acc | tee -a results_measured.txt
  done
done
