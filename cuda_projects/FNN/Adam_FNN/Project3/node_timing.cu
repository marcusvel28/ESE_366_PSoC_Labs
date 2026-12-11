//**************************************************************************
//
// File Name : "node_timing.cu"
// Title : per-node timing for the Process Graph (Project 3)
// Target Hardware : NVIDIA Jetson Orin Nano
//
//**************************************************************************
#include <stdio.h>
#include <cuda_runtime.h>
#include "node_timing.cuh"

#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>      // header-only NVTX v3, ships with the CUDA toolkit
#endif

const char *node_kind_name[NK_COUNT] = {
    "forward", "softmax_delta", "transpose_W", "delta_backward",
    "transpose_in", "weight_update", "bias_update"
};

#ifdef NODE_TIMING
static int enabled = 1;
static cudaEvent_t ev_start[NK_COUNT][NT_MAX_LAYERS], ev_stop[NK_COUNT][NT_MAX_LAYERS];
static int    pending[NK_COUNT][NT_MAX_LAYERS];    // recorded since the last collect
static double total_ms[NK_COUNT][NT_MAX_LAYERS];
static long   calls[NK_COUNT][NT_MAX_LAYERS];
#endif

void node_timing_init()
{
#ifdef NODE_TIMING
    for (int k = 0; k < NK_COUNT; k++)
        for (int l = 0; l < NT_MAX_LAYERS; l++) {
            cudaEventCreate(&ev_start[k][l]);
            cudaEventCreate(&ev_stop[k][l]);
            pending[k][l] = 0;  total_ms[k][l] = 0.0;  calls[k][l] = 0;
        }
#endif
}

void node_timing_enable(int on)
{
#ifdef NODE_TIMING
    enabled = on;
#else
    (void)on;
#endif
}

void node_begin(int kind, int layer)
{
#ifdef USE_NVTX
    char name[48];
    snprintf(name, sizeof(name), "%s L%d", node_kind_name[kind], layer);
    nvtxRangePushA(name);
#endif
#ifdef NODE_TIMING
    if (enabled) cudaEventRecord(ev_start[kind][layer]);
#endif
}

void node_end(int kind, int layer)
{
#ifdef NODE_TIMING
    if (enabled) { cudaEventRecord(ev_stop[kind][layer]); pending[kind][layer] = 1; }
#endif
#ifdef USE_NVTX
    nvtxRangePop();
#endif
}

void node_timing_collect()
{
#ifdef NODE_TIMING
    if (!enabled) return;
    cudaDeviceSynchronize();
    for (int k = 0; k < NK_COUNT; k++)
        for (int l = 0; l < NT_MAX_LAYERS; l++)
            if (pending[k][l]) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_start[k][l], ev_stop[k][l]);
                total_ms[k][l] += ms;  calls[k][l]++;  pending[k][l] = 0;
            }
#endif
}

void node_timing_report(const char *label, const char *device)
{
#ifdef NODE_TIMING
    FILE *csv = fopen("node_times.csv", "a");
    if (csv) fseek(csv, 0, SEEK_END);
    if (csv && ftell(csv) == 0) fprintf(csv, "label,device,node,layer,avg_us,calls\n");

    double sum_us = 0.0;
    printf("  %-16s %5s %12s %8s\n", "node", "layer", "avg us/batch", "calls");
    for (int k = 0; k < NK_COUNT; k++)
        for (int l = 0; l < NT_MAX_LAYERS; l++)
            if (calls[k][l] > 0) {
                double us = 1000.0 * total_ms[k][l] / calls[k][l];
                sum_us += us;
                printf("  %-16s %5d %12.1f %8ld\n", node_kind_name[k], l, us, calls[k][l]);
                if (csv) fprintf(csv, "%s,%s,%s,%d,%.3f,%ld\n",
                                 label, device, node_kind_name[k], l, us, calls[k][l]);
                total_ms[k][l] = 0.0;  calls[k][l] = 0;
            }
    printf("  %-16s %5s %12.1f\n", "sum of nodes", "", sum_us);
    if (csv) fclose(csv);
#else
    (void)label; (void)device;
#endif
}
