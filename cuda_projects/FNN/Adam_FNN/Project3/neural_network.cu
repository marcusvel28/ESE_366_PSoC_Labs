//**************************************************************************
//
// File Name : "neural_network.cu"
// Title : neural_network
// Date : 11/09/2026
// Version : 1.2
// Target Hardware : NVIDIA Jetson Orin Nano
// Author : Adam Roccanova
//
// Revision History : 1.1 - NODE_BEGIN/NODE_END around every launch (Project 3)
//                    1.2 - CPU-mapped nodes on a second stream with event dependencies (Project 3)
//
//
//**************************************************************************

#include <string.h>
#include <math.h>
#include "neural_network.cuh"
#include "node_timing.cuh"
#include <omp.h>

// ---------------------------------------------------------------------------
// HW/SW partition support (Project 3).  The CPU flags assume the 2-weight-layer network.
// ---------------------------------------------------------------------------
#ifdef CPU_TIN0
#define S_TIN0 1
#else
#define S_TIN0 0
#endif
#ifdef CPU_TIN1
#define S_TIN1 1
#else
#define S_TIN1 0
#endif
#ifdef CPU_TW
#define S_TW 1
#else
#define S_TW 0
#endif
#ifdef CPU_WU1
#define S_WU1 1
#else
#define S_WU1 0
#endif
#ifdef CPU_BU0
#define S_BU0 1
#else
#define S_BU0 0
#endif
#ifdef CPU_BU1
#define S_BU1 1
#else
#define S_BU1 0
#endif

// Buffers touched by a CPU-mapped node must be host-accessible: pinned + mapped memory
// (same pointer on the GPU through UVA).  Everything else stays in ordinary device memory.
enum { B_W, B_B, B_O, B_D, B_IT, B_WT };
static int host_visible(int k, int i)
{
    int h = 0;
    (void)k; (void)i;
#ifdef CPU_TW
    if ((k == B_W || k == B_WT) && i == 1) h = 1;
#endif
#ifdef CPU_WU1
    if ((k == B_W || k == B_IT || k == B_D) && i == 1) h = 1;
#endif
#ifdef CPU_BU1
    if ((k == B_B || k == B_D) && i == 1) h = 1;
#endif
#ifdef CPU_BU0
    if ((k == B_B || k == B_D) && i == 0) h = 1;
#endif
#ifdef CPU_TIN0
    if (k == B_IT && i == 0) h = 1;
#endif
#ifdef CPU_TIN1
    if ((k == B_O && i == 0) || (k == B_IT && i == 1)) h = 1;
#endif
    return h;
}

static float* alloc_buf(size_t count, int host)
{
    float *p;
    if (host) { CHECK(cudaHostAlloc((void**)&p, count * sizeof(float), cudaHostAllocMapped)); memset(p, 0, count * sizeof(float)); }
    else      { CHECK(cudaMalloc(&p, count * sizeof(float)));  CHECK(cudaMemset(p, 0, count * sizeof(float))); }
    return p;
}

static void free_buf(void *p)
{
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeHost) cudaFreeHost(p);
    else cudaFree(p);
    cudaGetLastError();
}

// ---- CPU stream, per-node events and a small RAW/WAR/WAW hazard tracker ------
// GPU nodes go to the default stream, CPU nodes to cpu_stream (as host functions).
// Before a node is issued, its stream waits on the event of every node on the OTHER stream
// that produced/consumed a buffer it touches.  Same-stream order needs no event.
#define NNODES (NK_COUNT * NT_MAX_LAYERS)
#define NID(k, l) ((k) * NT_MAX_LAYERS + (l))
static cudaStream_t cpu_stream;
static cudaEvent_t  node_ev[NNODES], join_ev;
static int          node_stream[NNODES];
static int          rt_ready = 0;

typedef struct { const void *p; int w; int nr; int r[32]; } Buf;
static Buf bufs[64];
static int nbufs = 0;

static Buf* buf_of(const void *p)
{
    for (int i = 0; i < nbufs; i++) if (bufs[i].p == p) return &bufs[i];
    bufs[nbufs].p = p; bufs[nbufs].w = -1; bufs[nbufs].nr = 0;
    return &bufs[nbufs++];
}

static void rt_init()
{
    if (rt_ready) return;
    CHECK(cudaStreamCreateWithFlags(&cpu_stream, cudaStreamNonBlocking));
    for (int i = 0; i < NNODES; i++) { CHECK(cudaEventCreateWithFlags(&node_ev[i], cudaEventDisableTiming)); node_stream[i] = -1; }
    CHECK(cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming));
    rt_ready = 1;
}

static void dep_wait(int stream, int other)
{
    if (other >= 0 && node_stream[other] != stream)
        CHECK(cudaStreamWaitEvent(stream ? cpu_stream : 0, node_ev[other], 0));
}

static void issue_begin(int stream, const void **rd, int nrd, const void **wr, int nwr)
{
    for (int i = 0; i < nrd; i++) if (rd[i]) dep_wait(stream, buf_of(rd[i])->w);
    for (int i = 0; i < nwr; i++) if (wr[i]) {
        Buf *b = buf_of(wr[i]);
        dep_wait(stream, b->w);
        for (int j = 0; j < b->nr; j++) dep_wait(stream, b->r[j]);
    }
}

static void issue_end(int me, int stream, const void **rd, int nrd, const void **wr, int nwr)
{
    CHECK(cudaEventRecord(node_ev[me], stream ? cpu_stream : 0));
    node_stream[me] = stream;
    for (int i = 0; i < nrd; i++) if (rd[i]) {
        Buf *b = buf_of(rd[i]); int have = 0;
        for (int j = 0; j < b->nr; j++) have |= (b->r[j] == me);
        if (!have && b->nr < 32) b->r[b->nr++] = me;
    }
    for (int i = 0; i < nwr; i++) if (wr[i]) { Buf *b = buf_of(wr[i]); b->w = me; b->nr = 0; }
}

void nn_join(void)
{
    if (!rt_ready) return;
    CHECK(cudaEventRecord(join_ev, cpu_stream));
    CHECK(cudaStreamWaitEvent(0, join_ev, 0));
}

// ---- CPU versions of the nodes (OpenMP), run as host functions on cpu_stream ---
enum { OP_TRANSPOSE, OP_BIAS, OP_WUPD };
typedef struct { int op; const float *a, *b; float *c; float lr; int M, N, K; } CpuTask;
#define TASK_RING 65536            // far more than the tasks issued between two syncs of an epoch
static CpuTask task_ring[TASK_RING];
static unsigned task_i = 0;

static void CUDART_CB cpu_task_fn(void *u)
{
    CpuTask *t = (CpuTask*)u;
    if (t->op == OP_TRANSPOSE) {                        // c[cols x rows] = a[rows x cols]^T  (M=rows, N=cols)
        #pragma omp parallel for num_threads(CPU_THREADS)
        for (int y = 0; y < t->M; y++)
            for (int x = 0; x < t->N; x++) t->c[(size_t)x * t->M + y] = t->a[(size_t)y * t->N + x];
    } else if (t->op == OP_BIAS) {                      // c[N] -= lr * colsum(a[M x N])
        #pragma omp parallel for num_threads(CPU_THREADS)
        for (int j = 0; j < t->N; j++) {
            float sum = 0.0f;
            for (int r = 0; r < t->M; r++) sum += t->a[(size_t)r * t->N + j];
            t->c[j] -= t->lr * sum;
        }
    } else {                                            // c[M x N] -= lr * a[M x K] * b[K x N]
        #pragma omp parallel for num_threads(CPU_THREADS)
        for (int i = 0; i < t->M; i++) {
            float acc[1024];                            // N <= 1024 (HIDDEN or 10)
            for (int j = 0; j < t->N; j++) acc[j] = 0.0f;
            for (int k = 0; k < t->K; k++) {
                float av = t->a[(size_t)i * t->K + k];
                const float *d = t->b + (size_t)k * t->N;
                for (int j = 0; j < t->N; j++) acc[j] += av * d[j];
            }
            for (int j = 0; j < t->N; j++) t->c[(size_t)i * t->N + j] -= t->lr * acc[j];
        }
    }
}

static void cpu_enqueue(int op, const float *a, const float *b, float *c, float lr, int M, int N, int K)
{
    CpuTask *t = &task_ring[task_i++ % TASK_RING];
    t->op = op; t->a = a; t->b = b; t->c = c; t->lr = lr; t->M = M; t->N = N; t->K = K;
    CHECK(cudaLaunchHostFunc(cpu_stream, cpu_task_fn, t));
}

Neural_Network nn_create(const int *sizes, int num_layers, int batch, float lr)
{
    Neural_Network nn;
    int L = num_layers - 1;
    nn.num_layers = num_layers;  nn.batch_size = batch;  nn.lr = lr;  nn.input = NULL;  nn.input_host = NULL;
    rt_init();
    nn.layer_sizes = (int*)malloc(num_layers * sizeof(int));
    memcpy(nn.layer_sizes, sizes, num_layers * sizeof(int));

    nn.weights = (float**)malloc(L * sizeof(float*));
    nn.bias    = (float**)malloc(L * sizeof(float*));
    nn.outputs = (float**)malloc(L * sizeof(float*));
    nn.deltas  = (float**)malloc(L * sizeof(float*));
    nn.inT     = (float**)malloc(L * sizeof(float*));
    nn.WT      = (float**)malloc(L * sizeof(float*));

    for (int i = 0; i < L; i++)
    {
        int Kin = sizes[i], Nout = sizes[i + 1];

        // random weights in [-limit, limit] (He initialization, suited to ReLU)
        float *w = (float*)malloc((size_t)Kin * Nout * sizeof(float));
        float limit = sqrtf(6.0f / Kin);
        for (int j = 0; j < Kin * Nout; j++) w[j] = limit * (2.0f * rand() / RAND_MAX - 1.0f);
        nn.weights[i] = alloc_buf((size_t)Kin * Nout, host_visible(B_W, i));
        CHECK(cudaMemcpy(nn.weights[i], w, (size_t)Kin * Nout * sizeof(float), cudaMemcpyDefault));
        free(w);

        nn.bias[i]    = alloc_buf(Nout,                   host_visible(B_B, i));
        nn.outputs[i] = alloc_buf((size_t)batch * Nout,   host_visible(B_O, i));
        nn.deltas[i]  = alloc_buf((size_t)batch * Nout,   host_visible(B_D, i));
        nn.inT[i]     = alloc_buf((size_t)Kin * batch,    host_visible(B_IT, i));
        nn.WT[i]      = alloc_buf((size_t)Nout * Kin,     host_visible(B_WT, i));
    }
    nn.d_loss = alloc_buf(1, 0);
    return nn;
}

void nn_free(Neural_Network nn)
{
    cudaDeviceSynchronize();  cudaStreamSynchronize(cpu_stream);
    for (int i = 0; i < nn.num_layers - 1; i++) {
        free_buf(nn.weights[i]); free_buf(nn.bias[i]);   free_buf(nn.outputs[i]);
        free_buf(nn.deltas[i]);  free_buf(nn.inT[i]);    free_buf(nn.WT[i]);
    }
    free_buf(nn.d_loss);
    free(nn.weights); free(nn.bias); free(nn.outputs);
    free(nn.deltas);  free(nn.inT);  free(nn.WT);  free(nn.layer_sizes);
}

// ---------------------------------------------------------------------------
// Forward pass.  Set nn.input to the batch first.
// ---------------------------------------------------------------------------
void forward_propagation(Neural_Network nn)
{
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    int M = nn.batch_size;

    for (int i = 0; i < nn.num_layers - 1; i++)
    {
        int K = nn.layer_sizes[i];                       // inputs to this layer
        int N = nn.layer_sizes[i + 1];                   // neurons in this layer
        const float *in = (i == 0) ? nn.input : nn.outputs[i - 1];
        int relu = (i < nn.num_layers - 2);              // no ReLU on the last layer

        const void *rd[3] = { (i == 0) ? NULL : (const void*)nn.outputs[i - 1], nn.weights[i], nn.bias[i] };
        const void *wr[1] = { nn.outputs[i] };
        issue_begin(0, rd, 3, wr, 1);
        NODE_BEGIN(NK_FORWARD, i);
        forward<<<grid2D(N, M), block>>>(in, nn.weights[i], nn.bias[i], nn.outputs[i],
                                         M, N, K, relu);
        NODE_END(NK_FORWARD, i);
        issue_end(NID(NK_FORWARD, i), 0, rd, 3, wr, 1);
    }
    CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Backward pass + weight update. Run forward_propagation on the SAME batch first.
// labels: device array of `batch_size` ints (0-9).
//
//   PHASE 1: delta for the output layer
//   PHASE 2: delta for each hidden layer, going backward
//   PHASE 3: update every layer's weights and biases
//
// Phase 3 comes after ALL deltas are computed, so phase 2 always sees the old weights.
// ---------------------------------------------------------------------------
void backward_propagation(Neural_Network nn, const int *labels)
{
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    int M = nn.batch_size;
    int L = nn.num_layers - 1;

    // ---- PHASE 1: output layer delta (and the loss) ------------------------
    {
        const void *rd[1] = { nn.outputs[L - 1] }, *wr[1] = { nn.deltas[L - 1] };
        issue_begin(0, rd, 1, wr, 1);
        NODE_BEGIN(NK_SOFTMAX, L - 1);
        softmax_delta<<<GRID1D(M), THREADS_1D>>>(nn.outputs[L - 1], labels, nn.deltas[L - 1],
                                                 nn.d_loss, M, nn.layer_sizes[L]);
        NODE_END(NK_SOFTMAX, L - 1);
        issue_end(NID(NK_SOFTMAX, L - 1), 0, rd, 1, wr, 1);
    }

    // ---- PHASE 2: hidden layer deltas, last hidden layer first -------------
    //   delta[i-1] = (delta[i] * W[i]^T) masked by relu'(outputs[i-1])
    for (int i = L - 1; i >= 1; i--)
    {
        int Kin  = nn.layer_sizes[i];
        int Nout = nn.layer_sizes[i + 1];

        // W is Kin x Nout -> WT is Nout x Kin
        {
            const void *rd[1] = { nn.weights[i] }, *wr[1] = { nn.WT[i] };
            issue_begin(S_TW, rd, 1, wr, 1);
            NODE_BEGIN(NK_TRANSPOSE_W, i);
            if (S_TW) cpu_enqueue(OP_TRANSPOSE, nn.weights[i], NULL, nn.WT[i], 0.0f, Kin, Nout, 0);
            else matrix_transpose<<<grid2D(Nout, Kin), block>>>(nn.weights[i], nn.WT[i], Kin, Nout);
            NODE_END(NK_TRANSPOSE_W, i);
            issue_end(NID(NK_TRANSPOSE_W, i), S_TW, rd, 1, wr, 1);
        }

        // deltas[i-1] (M x Kin) = deltas[i] (M x Nout) * WT (Nout x Kin)
        {
            const void *rd[3] = { nn.deltas[i], nn.WT[i], nn.outputs[i - 1] }, *wr[1] = { nn.deltas[i - 1] };
            issue_begin(0, rd, 3, wr, 1);
            NODE_BEGIN(NK_DELTA_BACK, i - 1);
            delta_backward<<<grid2D(Kin, M), block>>>(nn.deltas[i], nn.WT[i], nn.deltas[i - 1],
                                                      nn.outputs[i - 1], M, Kin, Nout);
            NODE_END(NK_DELTA_BACK, i - 1);
            issue_end(NID(NK_DELTA_BACK, i - 1), 0, rd, 3, wr, 1);
        }
    }

    // ---- PHASE 3: update weights and biases of every layer -----------------
    //   W -= lr * (input^T * delta)        b -= lr * (sum of delta over the batch)
    for (int i = 0; i < L; i++)
    {
        int Kin  = nn.layer_sizes[i];
        int Nout = nn.layer_sizes[i + 1];
        const float *in = (i == 0) ? nn.input : nn.outputs[i - 1];

        // in is M x Kin -> inT is Kin x M
        {
            int st = (i == 0) ? S_TIN0 : S_TIN1;
            const void *rd[1] = { (i == 0) ? NULL : (const void*)in }, *wr[1] = { nn.inT[i] };
            issue_begin(st, rd, 1, wr, 1);
            NODE_BEGIN(NK_TRANSPOSE_IN, i);
            if (st) cpu_enqueue(OP_TRANSPOSE, (i == 0) ? nn.input_host : in, NULL, nn.inT[i], 0.0f, M, Kin, 0);
            else matrix_transpose<<<grid2D(Kin, M), block>>>(in, nn.inT[i], M, Kin);
            NODE_END(NK_TRANSPOSE_IN, i);
            issue_end(NID(NK_TRANSPOSE_IN, i), st, rd, 1, wr, 1);
        }

        // W (Kin x Nout) -= lr * inT (Kin x M) * delta (M x Nout)
        {
            int st = (i == 1) ? S_WU1 : 0;
            const void *rd[3] = { nn.inT[i], nn.deltas[i], nn.weights[i] }, *wr[1] = { nn.weights[i] };
            issue_begin(st, rd, 3, wr, 1);
            NODE_BEGIN(NK_WEIGHT_UPD, i);
            if (st) cpu_enqueue(OP_WUPD, nn.inT[i], nn.deltas[i], nn.weights[i], nn.lr, Kin, Nout, M);
            else weight_grad_update<<<grid2D(Nout, Kin), block>>>(nn.inT[i], nn.deltas[i], nn.weights[i],
                                                                  nn.lr, Kin, Nout, M);
            NODE_END(NK_WEIGHT_UPD, i);
            issue_end(NID(NK_WEIGHT_UPD, i), st, rd, 3, wr, 1);
        }
        {
            int st = (i == 0) ? S_BU0 : S_BU1;
            const void *rd[2] = { nn.deltas[i], nn.bias[i] }, *wr[1] = { nn.bias[i] };
            issue_begin(st, rd, 2, wr, 1);
            NODE_BEGIN(NK_BIAS_UPD, i);
            if (st) cpu_enqueue(OP_BIAS, nn.deltas[i], NULL, nn.bias[i], nn.lr, M, Nout, 0);
            else col_sum_update<<<GRID1D(Nout), THREADS_1D>>>(nn.deltas[i], nn.bias[i], nn.lr, M, Nout);
            NODE_END(NK_BIAS_UPD, i);
            issue_end(NID(NK_BIAS_UPD, i), st, rd, 2, wr, 1);
        }
    }
    CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Evaluation: fraction of images whose largest output matches the label
// ---------------------------------------------------------------------------
float evaluate(Neural_Network nn, const float *d_x, const int *h_labels, int n, int dim, int *d_pred)
{
    int M = nn.batch_size;
    int last = nn.num_layers - 2;                        // index of the output layer
    int *pred = (int*)malloc(M * sizeof(int));
    int correct = 0;

    for (int start = 0; start < n; start += M)
    {
        nn.input = d_x + (size_t)start * dim;
        forward_propagation(nn);
        argmax_rows<<<GRID1D(M), THREADS_1D>>>(nn.outputs[last], d_pred, M,
                                               nn.layer_sizes[nn.num_layers - 1]);
        CHECK(cudaMemcpy(pred, d_pred, M * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < M; i++) correct += (pred[i] == h_labels[start + i]);
    }
    free(pred);
    return (float)correct / n;
}
