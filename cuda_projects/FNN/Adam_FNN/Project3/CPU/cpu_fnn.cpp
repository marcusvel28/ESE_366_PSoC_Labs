//**************************************************************************
//
// File Name : "cpu_fnn.cpp"
// Title : CPU-only FNN (Project 3 baseline)
// Target Hardware : NVIDIA Jetson Orin Nano (6-core Arm Cortex-A78AE)
//
// Same network, same He initialization (same rand() sequence), same learning rate
// and the SAME Process Graph nodes as the CUDA version, one function per node,
// so every node gets a software execution time for the partitioning cost function.
//
// Build (see Makefile):
//   g++ -O3 -mcpu=native            cpu_fnn.cpp -o cpu_mnist              single core
//   g++ -O3 -mcpu=native -fopenmp   cpu_fnn.cpp -o cpu_mnist_omp          all 6 cores
//   add -DCIFAR for CIFAR-10;  -DBATCH= -DHIDDEN= -DEPOCHS= -DLR= to override sizes
//   add -ffast-math -DFAST_MATH for the reduced-precision variant
//
//**************************************************************************
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif

// ---------------------------------------------------------------------------
// Settings (same defaults as the CUDA mains)
// ---------------------------------------------------------------------------
#ifdef CIFAR
  #ifndef BATCH
  #define BATCH  100
  #endif
  #ifndef HIDDEN
  #define HIDDEN 256
  #endif
  #ifndef EPOCHS
  #define EPOCHS 20
  #endif
  #ifndef LR
  #define LR     0.02f
  #endif
  #define DATASET  "CIFAR"
  #define DATA_DIR "data/cifar-10-binary_tar/cifar-10-batches-bin"
  #define IMG_DIM  3072
#else
  #ifndef BATCH
  #define BATCH  100
  #endif
  #ifndef HIDDEN
  #define HIDDEN 64
  #endif
  #ifndef EPOCHS
  #define EPOCHS 5
  #endif
  #ifndef LR
  #define LR     0.1f
  #endif
  #define DATASET  "MNIST"
  #define DATA_DIR "data"
#endif

#ifdef FAST_MATH
#define FAST_TAG "_fast"
#else
#define FAST_TAG ""
#endif

// ---------------------------------------------------------------------------
// Per-node timing (same node names and CSV format as node_timing.cu)
// ---------------------------------------------------------------------------
enum NodeKind { NK_FORWARD = 0, NK_SOFTMAX, NK_TRANSPOSE_W, NK_DELTA_BACK,
                NK_TRANSPOSE_IN, NK_WEIGHT_UPD, NK_BIAS_UPD, NK_COUNT };
#define NT_MAX_LAYERS 8
static const char *node_kind_name[NK_COUNT] = {
    "forward", "softmax_delta", "transpose_W", "delta_backward",
    "transpose_in", "weight_update", "bias_update" };

typedef std::chrono::steady_clock Clock;
static double total_us[NK_COUNT][NT_MAX_LAYERS];
static long   calls[NK_COUNT][NT_MAX_LAYERS];
static int    timing_on = 1;

struct NodeTimer {                       // times one node from construction to destruction
    int k, l;  Clock::time_point t0;
    NodeTimer(int k_, int l_) : k(k_), l(l_), t0(Clock::now()) {}
    ~NodeTimer() {
        if (!timing_on) return;
        total_us[k][l] += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        calls[k][l]++;
    }
};
#define NODE(k, l) NodeTimer node_timer_((k), (l))

static void node_timing_report(const char *label, const char *device)
{
    FILE *csv = fopen("node_times.csv", "a");
    if (csv) fseek(csv, 0, SEEK_END);
    if (csv && ftell(csv) == 0) fprintf(csv, "label,device,node,layer,avg_us,calls\n");
    double sum = 0.0;
    printf("  %-16s %5s %12s %8s\n", "node", "layer", "avg us/batch", "calls");
    for (int k = 0; k < NK_COUNT; k++)
        for (int l = 0; l < NT_MAX_LAYERS; l++)
            if (calls[k][l] > 0) {
                double us = total_us[k][l] / calls[k][l];
                sum += us;
                printf("  %-16s %5d %12.1f %8ld\n", node_kind_name[k], l, us, calls[k][l]);
                if (csv) fprintf(csv, "%s,%s,%s,%d,%.3f,%ld\n", label, device, node_kind_name[k], l, us, calls[k][l]);
                total_us[k][l] = 0.0;  calls[k][l] = 0;
            }
    printf("  %-16s %5s %12.1f\n", "sum of nodes", "", sum);
    if (csv) fclose(csv);
}

// ---------------------------------------------------------------------------
// Node implementations (row-major, same shapes and argument order as the kernels)
// Inner loops run over contiguous memory so g++ -O3 vectorizes them with NEON.
// ---------------------------------------------------------------------------

// out[M x N] = in[M x K] * W[K x N] + b, optional ReLU
static void cpu_forward(const float *in, const float *W, const float *b, float *out,
                        int M, int N, int K, int relu)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        float *o = out + (size_t)i * N;
        for (int j = 0; j < N; j++) o[j] = b[j];
        for (int k = 0; k < K; k++) {
            float a = in[(size_t)i * K + k];
            const float *w = W + (size_t)k * N;
            for (int j = 0; j < N; j++) o[j] += a * w[j];
        }
        if (relu) for (int j = 0; j < N; j++) o[j] = fmaxf(o[j], 0.0f);
    }
}

// delta = (softmax(z) - onehot(label)) / M ; returns the summed cross-entropy loss
static float cpu_softmax_delta(const float *z, const int *labels, float *delta, int M, int C)
{
    float loss = 0.0f;
    #pragma omp parallel for reduction(+:loss) schedule(static)
    for (int r = 0; r < M; r++) {
        const float *zr = z + (size_t)r * C;
        float m = zr[0];
        for (int c = 1; c < C; c++) m = fmaxf(m, zr[c]);
        float s = 0.0f;
        for (int c = 0; c < C; c++) s += expf(zr[c] - m);
        for (int c = 0; c < C; c++) {
            float p = expf(zr[c] - m) / s;
            delta[(size_t)r * C + c] = (p - (c == labels[r] ? 1.0f : 0.0f)) / M;
            if (c == labels[r]) loss += -logf(fmaxf(p, 1e-12f));
        }
    }
    return loss;
}

// B[cols x rows] = A[rows x cols]^T
static void cpu_transpose(const float *A, float *B, int rows, int cols)
{
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < rows; y++)
        for (int x = 0; x < cols; x++)
            B[(size_t)x * rows + y] = A[(size_t)y * cols + x];
}

// W[M x N] -= lr * inT[M x K] * D[K x N]
static void cpu_weight_grad_update(const float *inT, const float *D, float *W, float lr,
                                   int M, int N, int K)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        float *w = W + (size_t)i * N;
        for (int k = 0; k < K; k++) {
            float a = lr * inT[(size_t)i * K + k];
            const float *d = D + (size_t)k * N;
            for (int j = 0; j < N; j++) w[j] -= a * d[j];
        }
    }
}

// b[N] -= lr * column sums of D[M x N]
static void cpu_col_sum_update(const float *D, float *b, float lr, int M, int N)
{
    for (int c = 0; c < N; c++) {
        float s = 0.0f;
        for (int r = 0; r < M; r++) s += D[(size_t)r * N + c];
        b[c] -= lr * s;
    }
}

// Dprev[M x N] = (D[M x K] * WT[K x N]) masked by relu'(act)
static void cpu_delta_backward(const float *D, const float *WT, float *Dprev, const float *act,
                               int M, int N, int K)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        float *o = Dprev + (size_t)i * N;
        for (int j = 0; j < N; j++) o[j] = 0.0f;
        for (int k = 0; k < K; k++) {
            float a = D[(size_t)i * K + k];
            const float *w = WT + (size_t)k * N;
            for (int j = 0; j < N; j++) o[j] += a * w[j];
        }
        const float *ac = act + (size_t)i * N;
        for (int j = 0; j < N; j++) o[j] = (ac[j] > 0.0f) ? o[j] : 0.0f;
    }
}

static void cpu_argmax_rows(const float *a, int *pred, int M, int C)
{
    for (int r = 0; r < M; r++) {
        int best = 0;
        for (int c = 1; c < C; c++) if (a[(size_t)r * C + c] > a[(size_t)r * C + best]) best = c;
        pred[r] = best;
    }
}

// ---------------------------------------------------------------------------
// Network (mirrors Neural_Network in neural_network.cuh, host memory only)
// ---------------------------------------------------------------------------
struct Net {
    int L, sizes[8], M;  float lr;  const float *input;
    float *W[8], *b[8], *out[8], *delta[8], *inT[8], *WT[8];
};

static Net net_create(const int *sizes, int num_layers, int batch, float lr)
{
    Net n;  n.L = num_layers - 1;  n.M = batch;  n.lr = lr;  n.input = NULL;
    memcpy(n.sizes, sizes, num_layers * sizeof(int));
    for (int i = 0; i < n.L; i++) {
        int Kin = sizes[i], Nout = sizes[i + 1];
        n.W[i] = (float*)malloc((size_t)Kin * Nout * sizeof(float));
        float limit = sqrtf(6.0f / Kin);           // same He init and rand() order as nn_create
        for (int j = 0; j < Kin * Nout; j++) n.W[i][j] = limit * (2.0f * rand() / RAND_MAX - 1.0f);
        n.b[i]     = (float*)calloc(Nout, sizeof(float));
        n.out[i]   = (float*)calloc((size_t)batch * Nout, sizeof(float));
        n.delta[i] = (float*)calloc((size_t)batch * Nout, sizeof(float));
        n.inT[i]   = (float*)calloc((size_t)Kin * batch, sizeof(float));
        n.WT[i]    = (float*)calloc((size_t)Nout * Kin, sizeof(float));
    }
    return n;
}

static void net_free(Net &n)
{
    for (int i = 0; i < n.L; i++) {
        free(n.W[i]); free(n.b[i]); free(n.out[i]); free(n.delta[i]); free(n.inT[i]); free(n.WT[i]);
    }
}

static void forward_propagation(Net &n)
{
    for (int i = 0; i < n.L; i++) {
        NODE(NK_FORWARD, i);
        const float *in = (i == 0) ? n.input : n.out[i - 1];
        cpu_forward(in, n.W[i], n.b[i], n.out[i], n.M, n.sizes[i + 1], n.sizes[i], i < n.L - 1);
    }
}

static float backward_propagation(Net &n, const int *labels)
{
    int M = n.M, L = n.L;
    float loss;
    { NODE(NK_SOFTMAX, L - 1);
      loss = cpu_softmax_delta(n.out[L - 1], labels, n.delta[L - 1], M, n.sizes[L]); }

    for (int i = L - 1; i >= 1; i--) {
        int Kin = n.sizes[i], Nout = n.sizes[i + 1];
        { NODE(NK_TRANSPOSE_W, i);  cpu_transpose(n.W[i], n.WT[i], Kin, Nout); }
        { NODE(NK_DELTA_BACK, i - 1);
          cpu_delta_backward(n.delta[i], n.WT[i], n.delta[i - 1], n.out[i - 1], M, Kin, Nout); }
    }
    for (int i = 0; i < L; i++) {
        int Kin = n.sizes[i], Nout = n.sizes[i + 1];
        const float *in = (i == 0) ? n.input : n.out[i - 1];
        { NODE(NK_TRANSPOSE_IN, i); cpu_transpose(in, n.inT[i], M, Kin); }
        { NODE(NK_WEIGHT_UPD, i);   cpu_weight_grad_update(n.inT[i], n.delta[i], n.W[i], n.lr, Kin, Nout, M); }
        { NODE(NK_BIAS_UPD, i);     cpu_col_sum_update(n.delta[i], n.b[i], n.lr, M, Nout); }
    }
    return loss;
}

static float evaluate(Net &n, const float *x, const int *labels, int count, int dim)
{
    int *pred = (int*)malloc(n.M * sizeof(int));
    int correct = 0;
    for (int start = 0; start < count; start += n.M) {
        n.input = x + (size_t)start * dim;
        forward_propagation(n);
        cpu_argmax_rows(n.out[n.L - 1], pred, n.M, n.sizes[n.L]);
        for (int i = 0; i < n.M; i++) correct += (pred[i] == labels[start + i]);
    }
    free(pred);
    return (float)correct / count;
}

// ---------------------------------------------------------------------------
// Data loading (same as the CUDA mains)
// ---------------------------------------------------------------------------
#ifdef CIFAR
static void load_cifar_batch(const char *name, float *x, int *y, int offset)
{
    char path[512];  snprintf(path, sizeof(path), "%s/%s", DATA_DIR, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    unsigned char rec[1 + IMG_DIM];
    for (int i = 0; i < 10000; i++) {
        if (fread(rec, 1, sizeof(rec), f) != sizeof(rec)) { fprintf(stderr, "short read in %s\n", path); exit(1); }
        y[offset + i] = rec[0];
        float *dst = x + (size_t)(offset + i) * IMG_DIM;
        for (int j = 0; j < IMG_DIM; j++) dst[j] = rec[1 + j] / 255.0f;
    }
    fclose(f);
}
#else
static unsigned int read_be32(FILE *f)
{
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) { fprintf(stderr, "bad MNIST file\n"); exit(1); }
    return ((unsigned)b[0] << 24) | ((unsigned)b[1] << 16) | ((unsigned)b[2] << 8) | b[3];
}
static float* load_images(const char *name, int *n, int *dim)
{
    char path[512];  snprintf(path, sizeof(path), "%s/%s", DATA_DIR, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    read_be32(f);  *n = read_be32(f);
    int rows = read_be32(f), cols = read_be32(f);
    *dim = rows * cols;
    size_t total = (size_t)(*n) * (*dim);
    unsigned char *raw = (unsigned char*)malloc(total);
    if (fread(raw, 1, total, f) != total) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    float *x = (float*)malloc(total * sizeof(float));
    for (size_t i = 0; i < total; i++) x[i] = raw[i] / 255.0f;
    free(raw);
    return x;
}
static int* load_labels(const char *name, int *n)
{
    char path[512];  snprintf(path, sizeof(path), "%s/%s", DATA_DIR, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    read_be32(f);  *n = read_be32(f);
    unsigned char *raw = (unsigned char*)malloc(*n);
    if (fread(raw, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    int *y = (int*)malloc(*n * sizeof(int));
    for (int i = 0; i < *n; i++) y[i] = raw[i];
    free(raw);
    return y;
}
#endif

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main()
{
    srand(1);
    int ntr, nte, dim;
    float *xtr, *xte;  int *ytr, *yte;

#ifdef CIFAR
    dim = IMG_DIM;  ntr = 50000;  nte = 10000;
    xtr = (float*)malloc((size_t)ntr * dim * sizeof(float));  ytr = (int*)malloc(ntr * sizeof(int));
    xte = (float*)malloc((size_t)nte * dim * sizeof(float));  yte = (int*)malloc(nte * sizeof(int));
    char name[64];
    for (int i = 0; i < 5; i++) {
        snprintf(name, sizeof(name), "data_batch_%d.bin", i + 1);
        load_cifar_batch(name, xtr, ytr, i * 10000);
    }
    load_cifar_batch("test_batch.bin", xte, yte, 0);
#else
    int dim2, n2;
    xtr = load_images("train-images-idx3-ubyte", &ntr, &dim);
    ytr = load_labels("train-labels-idx1-ubyte", &n2);
    xte = load_images("t10k-images-idx3-ubyte", &nte, &dim2);
    yte = load_labels("t10k-labels-idx1-ubyte", &n2);
#endif
    if (ntr % BATCH != 0 || nte % BATCH != 0) {
        fprintf(stderr, "BATCH (%d) must divide %d and %d\n", BATCH, ntr, nte);  return 1;
    }

    int sizes[] = { dim, HIDDEN, 10 };
    Net net = net_create(sizes, 3, BATCH, LR);
    int num_batches = ntr / BATCH;

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    char label[128];
    snprintf(label, sizeof(label), "%s_B%d_H%d_T%d%s", DATASET, BATCH, HIDDEN, threads, FAST_TAG);
    printf("CPU-only %s, %d thread(s)\n", DATASET, threads);

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        float loss = 0.0f;
        timing_on = 1;
        Clock::time_point t0 = Clock::now();
        for (int b = 0; b < num_batches; b++) {
            net.input = xtr + (size_t)b * BATCH * dim;
            forward_propagation(net);
            loss += backward_propagation(net, ytr + b * BATCH);
        }
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

        timing_on = 0;                                          // evaluation is not timed
        float acc = evaluate(net, xte, yte, nte, dim);
        printf("Epoch %d/%d  loss %.4f  test accuracy %.4f  train time %.1f ms\n",
               epoch + 1, EPOCHS, loss / (num_batches * BATCH), acc, ms);
        node_timing_report(label, "cpu");
    }

    net_free(net);
    free(xtr); free(xte); free(ytr); free(yte);
    return 0;
}
