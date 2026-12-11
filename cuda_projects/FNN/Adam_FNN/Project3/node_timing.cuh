//**************************************************************************
//
// File Name : "node_timing.cuh"
// Title : per-node timing for the Process Graph (Project 3)
// Target Hardware : NVIDIA Jetson Orin Nano
//
// Every kernel launch in neural_network.cu is wrapped in NODE_BEGIN / NODE_END,
// so each Process Graph node can be timed on its own.
//
//   -DUSE_NVTX     named NVTX ranges for the Nsight Systems timeline (no sync, near-zero cost)
//   -DNODE_TIMING  cudaEvent pair around every node; node_timing_collect() syncs once per
//                  batch and accumulates the GPU time of each node. Adds one sync per batch,
//                  so take TOTAL epoch times from a build WITHOUT this flag.
//   neither        the macros compile away; the code behaves exactly like Project 2.
//
//**************************************************************************
#ifndef NODE_TIMING_CUH
#define NODE_TIMING_CUH

#include <stdio.h>

// Node kinds. The layer index tells the instances apart:
//   forward L0 / L1          -> "Forward L0" / "Forward L1"
//   softmax_delta L1         -> "Softmax + delta"
//   transpose_W L1           -> "Transpose W1"
//   delta_backward L0        -> "Delta backward" (produces delta of layer 0)
//   transpose_in L0 / L1     -> "Transpose x" / "Transpose a0"
//   weight_update L0 / L1    -> "Weight update L0" / "Weight update L1"
//   bias_update L0 / L1      -> "Bias update L0" / "Bias update L1"
enum NodeKind {
    NK_FORWARD = 0, NK_SOFTMAX, NK_TRANSPOSE_W, NK_DELTA_BACK,
    NK_TRANSPOSE_IN, NK_WEIGHT_UPD, NK_BIAS_UPD, NK_COUNT
};
#define NT_MAX_LAYERS 8

extern const char *node_kind_name[NK_COUNT];

void node_timing_init();
void node_timing_enable(int on);                 // e.g. switch off during evaluate()
void node_begin(int kind, int layer);
void node_end(int kind, int layer);
void node_timing_collect();                      // once per training batch
// Prints average time per node and appends rows to node_times.csv, then resets.
// label identifies the run (dataset, sizes, flags); device is "gpu" or "cpu".
void node_timing_report(const char *label, const char *device);

#if defined(USE_NVTX) || defined(NODE_TIMING)
#define NODE_BEGIN(k, l) node_begin((k), (l))
#define NODE_END(k, l)   node_end((k), (l))
#else
#define NODE_BEGIN(k, l) ((void)0)
#define NODE_END(k, l)   ((void)0)
#endif

#endif // NODE_TIMING_CUH
