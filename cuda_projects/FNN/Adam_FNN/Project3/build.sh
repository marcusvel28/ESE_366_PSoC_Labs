#!/bin/bash
# Builds, for MNIST and CIFAR-10:
#   base_*  : Project 2 code, tile 16, unroll 4, everything on the GPU
#   sa_*    : partition from simulated annealing with the paper's cost function
#             (../hwsw_partition/paper_best_config.json): CPU = TW, BU1, BU0; GPU = the rest; tile 16, unroll 4
#   first_* : the earlier (superseded) partition, CPU = T_in0, TW, T_in1, WU1, BU1 -- kept as a measured data point
SRC="matrix_operations.cu neural_network.cu node_timing.cu"
OPT="-O3 -arch=sm_87 -Xcompiler -fopenmp -DBLOCK_SIZE=16 -DUNROLL=4 -DCPU_THREADS=1"

for ds in MNIST CIFAR; do
  l=$(echo $ds | tr 'A-Z' 'a-z')
  nvcc $OPT main_$ds.cu $SRC -o base_$l
  nvcc $OPT -DCPU_TW -DCPU_BU1 -DCPU_BU0 main_$ds.cu $SRC -o sa_$l
  nvcc $OPT -DCPU_TIN0 -DCPU_TW -DCPU_TIN1 -DCPU_WU1 -DCPU_BU1 main_$ds.cu $SRC -o first_$l
done
