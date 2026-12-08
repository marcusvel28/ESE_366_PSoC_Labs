// project3/engine.cu
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <iomanip>
#include <cstdint>

using namespace std;
using Clock = chrono::steady_clock;

#define CK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) \
        throw runtime_error(string(#x) + ": " + cudaGetErrorString(e)); \
} while (0)

double ms(Clock::time_point t) {
    return chrono::duration<double, milli>(Clock::now() - t).count();
}

template<class T>
__host__ __device__ float val(T x) {
    return (float)x;
}

template<>
__host__ __device__ float val(__half x) {
    return __half2float(x);
}

template<class T>
__host__ __device__ T cast(float x) {
    return (T)x;
}

template<>
__host__ __device__ __half cast(float x) {
    return __float2half(x);
}

enum Op {MM, BIAS, RELU, SOFT, DELTA, TRANS, BGRAD, RBACK, SGD};

// Shared CPU and GPU implementation of individual operations.
template<class T>
__host__ __device__ void item(
    int op, int j, const T* a, const T* b, T* c,
    int m, int n, int k, float rate
) {
    if (op == MM) {
        float s = 0;
        for (int t = 0; t < k; t++)
            s += val(a[(j/n)*k+t]) * val(b[t*n+j%n]);
        c[j] = cast<T>(s);
    }
    else if (op == BIAS)
        c[j] = cast<T>(val(a[j]) + val(b[j%n]));
    else if (op == RELU)
        c[j] = cast<T>(fmaxf(0, val(a[j])));
    else if (op == SOFT) {
        int p = j*n;
        float mx = val(a[p]), s = 0;

        for (int t = 1; t < n; t++)
            mx = fmaxf(mx, val(a[p+t]));

        for (int t = 0; t < n; t++)
            s += expf(val(a[p+t]) - mx);

        for (int t = 0; t < n; t++)
            c[p+t] = cast<T>(expf(val(a[p+t])-mx)/s);
    }
    else if (op == DELTA)
        c[j] = cast<T>(val(a[j]) - val(b[j]));
    else if (op == TRANS)
        c[(j%n)*m+j/n] = a[j];
    else if (op == BGRAD) {
        float s = 0;
        for (int t = 0; t < m; t++)
            s += val(a[t*n+j]);
        c[j] = cast<T>(s);
    }
    else if (op == RBACK)
        c[j] = cast<T>(val(b[j]) > 0 ? val(a[j]) : 0);
    else if (op == SGD)
        c[j] = cast<T>(val(a[j]) - rate*val(b[j]));
}

template<class T>
__global__ void linear(
    int op, const T* a, const T* b, T* c,
    int m, int n, int k, int count, float rate
) {
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j < count)
        item(op, j, a, b, c, m, n, k, rate);
}

template<class T>
__global__ void two_d(
    int op, const T* a, const T* b, T* c,
    int m, int n, int k
) {
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;

    if (x < n && y < m)
        item(op, y*n+x, a, b, c, m, n, k, 0);
}

template<class T, int S, int U>
__global__ void tiled(
    const T* a, const T* b, T* c,
    int m, int n, int k
) {
    __shared__ T A[S][S], B[S][S];

    int x = blockIdx.x*S + threadIdx.x;
    int y = blockIdx.y*S + threadIdx.y;
    float sum = 0;

    for (int p = 0; p < (k+S-1)/S; p++) {
        int ca = p*S + threadIdx.x;
        int rb = p*S + threadIdx.y;

        A[threadIdx.y][threadIdx.x] =
            (y < m && ca < k) ? a[y*k+ca] : cast<T>(0);

        B[threadIdx.y][threadIdx.x] =
            (rb < k && x < n) ? b[rb*n+x] : cast<T>(0);

        __syncthreads();

        for (int j = 0; j < S; j += U) {
            #pragma unroll
            for (int u = 0; u < U; u++)
                if (j+u < S)
                    sum += val(A[threadIdx.y][j+u])
                         * val(B[j+u][threadIdx.x]);
        }

        __syncthreads();
    }

    if (x < n && y < m)
        c[y*n+x] = cast<T>(sum);
}

bool valid_tile(int t) {
    return t == 6 || t == 8 || t == 10 || t == 12 ||
           t == 16 || t == 20 || t == 24 || t == 32;
}

struct Choice {
    string device = "GPU";
    int tile = 16, threads = 256, unroll = 4;
};

struct Metric {
    double sum = 0;
    int count = 0;
};

struct Transfer {
    long long bytes = 0;
    int count = 0;
    double elapsed = 0;
};

static map<string, Transfer> transfers;

// Maintains CPU and GPU copies of a tensor.
// Transfers occur only when the requested copy is outdated.
template<class T>
struct Tensor {
    vector<T> h;
    T* d = nullptr;
    bool hv = true, dv = false;
    bool gpu_enabled;

    Tensor(int n, bool gpu) : h(n), gpu_enabled(gpu) {}

    ~Tensor() {
        if (d) cudaFree(d);
    }

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    void alloc() {
        if (!gpu_enabled)
            throw runtime_error("GPU disabled");

        if (!d)
            CK(cudaMalloc((void**)&d, h.size()*sizeof(T)));
    }

    void copy(bool to_gpu) {
        auto t = Clock::now();
        size_t bytes = h.size()*sizeof(T);

        CK(cudaMemcpy(
            to_gpu ? (void*)d : (void*)h.data(),
            to_gpu ? (void*)h.data() : (void*)d,
            bytes,
            to_gpu ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost
        ));

        auto& r = transfers[to_gpu ? "HtoD" : "DtoH"];
        r.bytes += bytes;
        r.count++;
        r.elapsed += ms(t);
    }

    T* read(bool gpu) {
        if (gpu) {
            alloc();

            if (!dv) {
                if (!hv)
                    throw runtime_error("uninitialized tensor");

                copy(true);
                dv = true;
            }

            return d;
        }

        if (!hv) {
            if (!dv)
                throw runtime_error("uninitialized tensor");

            copy(false);
            hv = true;
        }

        return h.data();
    }

    T* write(bool gpu) {
        if (gpu) {
            alloc();
            hv = false;
            dv = true;
            return d;
        }

        hv = true;
        dv = false;
        return h.data();
    }
};

struct Options {
    string device = "GPU";
    string precision = "FP32";
    string plan = "-";
    string dataset = "data";
    string profile = "-";
    string out = "-";

    int batch = 32, h1 = 128, h2 = 64;
    int epochs = 20, tile = 16, threads = 256;
    int unroll = 4, limit = 0, seed = 42;

    bool synthetic = false;
};

struct Data {
    vector<unsigned char> x, y;
    int count = 0;
};

uint32_t be(ifstream& f) {
    unsigned char b[4];

    if (!f.read((char*)b, 4))
        throw runtime_error("bad IDX header");

    return (uint32_t(b[0]) << 24) |
           (uint32_t(b[1]) << 16) |
           (uint32_t(b[2]) << 8) |
           b[3];
}

string locate(string root, string name) {
    for (string p : {
        root + "/" + name,
        root + "/MNIST/raw/" + name,
        root + "/mnist/" + name
    }) {
        ifstream f(p, ios::binary);
        if (f) return p;
    }

    throw runtime_error("Missing uncompressed IDX file: " + root + "/" + name);
}

Data load(string root, bool train) {
    string p = train ? "train" : "t10k";

    ifstream a(locate(root, p+"-images-idx3-ubyte"), ios::binary);
    ifstream b(locate(root, p+"-labels-idx1-ubyte"), ios::binary);

    if (be(a) != 2051 || be(b) != 2049)
        throw runtime_error("bad IDX magic");

    int n = be(a), l = be(b), r = be(a), c = be(a);

    if (n != l || r != 28 || c != 28 || n <= 0)
        throw runtime_error("bad IDX dimensions");

    Data d;
    d.count = n;
    d.x.resize(size_t(n)*784);
    d.y.resize(n);

    if (!a.read((char*)d.x.data(), d.x.size()) ||
        !b.read((char*)d.y.data(), n))
        throw runtime_error("truncated IDX");

    for (auto y : d.y)
        if (y > 9) throw runtime_error("bad label");

    return d;
}

Data fake(int n) {
    Data d;
    d.count = n;
    d.x.resize(n*784);
    d.y.resize(n);

    mt19937 r(123);

    for (auto& v : d.x) v = r()%256;
    for (auto& v : d.y) v = r()%10;

    return d;
}

template<class T>
class Net {
    Options o;
    bool gpu;
    map<string, unique_ptr<Tensor<T>>> buf;
    map<string, Choice> plan;
    map<string, Metric> timings;
    bool profiling;

    Tensor<T>& get(string name, int size) {
        auto& p = buf[name];

        if (!p)
            p.reset(new Tensor<T>(size, gpu));

        if ((int)p->h.size() != size)
            throw runtime_error("tensor shape changed: " + name);

        return *p;
    }

    Choice choice(string name) {
        auto it = plan.find(name);
        if (it != plan.end()) return it->second;

        Choice c;
        c.device = o.device;
        c.tile = o.tile;
        c.threads = o.threads;
        c.unroll = o.unroll;

        return c;
    }

    void op(
        string name, int kind,
        string an, int as,
        string bn, int bs,
        string cn, int cs,
        int m, int n, int k = 0, float rate = 0
    ) {
        Choice p = choice(name);
        bool g = p.device == "GPU";

        int count = kind == SOFT ? m : kind == BGRAD ? n : cs;

        T* a = get(an, as).read(g);
        T* b = bn.empty() ? nullptr : get(bn, bs).read(g);
        T* c = get(cn, cs).write(g);

        if (profiling && gpu)
            CK(cudaDeviceSynchronize());

        auto start = Clock::now();

        if (!g) {
            for (int j = 0; j < count; j++)
                item(kind, j, a, b, c, m, n, k, rate);
        }
        else if (kind == MM || kind == BIAS || kind == TRANS) {
            dim3 block(p.tile, p.tile);
            dim3 grid(
                (n+p.tile-1)/p.tile,
                (m+p.tile-1)/p.tile
            );

            if (kind == MM && p.unroll) {
                #define LAUNCH(S) \
                    if (p.unroll == 4) \
                        tiled<T,S,4><<<grid,block>>>(a,b,c,m,n,k); \
                    else \
                        tiled<T,S,1><<<grid,block>>>(a,b,c,m,n,k)

                if (p.tile == 6) { LAUNCH(6); }
                else if (p.tile == 8) { LAUNCH(8); }
                else if (p.tile == 10) { LAUNCH(10); }
                else if (p.tile == 12) { LAUNCH(12); }
                else if (p.tile == 16) { LAUNCH(16); }
                else if (p.tile == 20) { LAUNCH(20); }
                else if (p.tile == 24) { LAUNCH(24); }
                else if (p.tile == 32) { LAUNCH(32); }
                else throw runtime_error("unsupported tile");

                #undef LAUNCH
            }
            else {
                two_d<<<grid,block>>>(kind,a,b,c,m,n,k);
            }
        }
        else {
            linear<<<(count+p.threads-1)/p.threads,p.threads>>>(
                kind,a,b,c,m,n,k,count,rate
            );
        }

        if (g) CK(cudaGetLastError());

        if (profiling) {
            if (g) CK(cudaDeviceSynchronize());

            auto& v = timings[name];
            v.sum += ms(start);
            v.count++;
        }
    }

    string s(string p, int i) {
        return p + to_string(i);
    }

public:
    int B;
    vector<int> dims;

    Net(Options opt)
        : o(opt),
          gpu(opt.device != "CPU" || opt.plan != "-"),
          profiling(opt.profile != "-"),
          B(opt.batch),
          dims{784, opt.h1, opt.h2, 10}
    {
        if (o.plan != "-") {
            ifstream f(o.plan);
            if (!f) throw runtime_error("cannot open plan");

            string name, dev;
            int tile, threads, unroll;

            while (f >> name >> dev >> tile >> threads >> unroll) {
                if ((dev != "GPU" && dev != "CPU") ||
                    !valid_tile(tile) ||
                    threads < 1 || threads > 1024 ||
                    (unroll != 0 && unroll != 1 && unroll != 4))
                    throw runtime_error("invalid plan");

                Choice c;
                c.device = dev;
                c.tile = tile;
                c.threads = threads;
                c.unroll = unroll;
                plan[name] = c;
            }
        }

        mt19937 rng(o.seed);

        for (int i = 1; i <= 3; i++) {
            int k = dims[i-1], n = dims[i];

            uniform_real_distribution<float> dist(
                -sqrtf(6.f/k), sqrtf(6.f/k)
            );

            auto* w = get(s("w",i),k*n).write(false);
            for (int j = 0; j < k*n; j++)
                w[j] = cast<T>(dist(rng));

            auto* bias = get(s("b",i),n).write(false);
            for (int j = 0; j < n; j++)
                bias[j] = cast<T>(0);
        }
    }

    void input(const Data& d, const vector<int>& ids, int start) {
        auto* x = get("a0",B*784).write(false);
        auto* y = get("target",B*10).write(false);

        for (int j = 0; j < B; j++) {
            int id = ids[(start+j)%ids.size()];

            for (int k = 0; k < 784; k++)
                x[j*784+k] = cast<T>(d.x[id*784+k]/255.f);

            for (int k = 0; k < 10; k++)
                y[j*10+k] = cast<T>(d.y[id] == k ? 1 : 0);
        }
    }

    void forward() {
        for (int i = 1; i <= 3; i++) {
            int k = dims[i-1], n = dims[i];
            string a = s("a",i);

            op(s("forward_matmul_",i), MM,
                s("a",i-1),B*k,s("w",i),k*n,a,B*n,B,n,k);

            op(s("forward_bias_",i), BIAS,
                a,B*n,s("b",i),n,a,B*n,B,n);

            if (i < 3)
                op(s("forward_relu_",i), RELU,
                    a,B*n,"",0,a,B*n,B,n);
        }

        op("softmax", SOFT,
            "a3",B*10,"",0,"prob",B*10,B,10);
    }

    void backward() {
        op("output_delta", DELTA,
            "prob",B*10,"target",B*10,"d3",B*10,B,10);

        for (int i = 3; i >= 1; i--) {
            int k = dims[i-1], n = dims[i];
            string d = s("d",i);

            if (i < 3) {
                int q = dims[i+1];

                op(s("transpose_weights_",i+1), TRANS,
                    s("w",i+1),n*q,"",0,s("tw",i),n*q,n,q);

                op(s("delta_matmul_",i), MM,
                    s("d",i+1),B*q,s("tw",i),n*q,d,B*n,B,n,q);

                op(s("relu_backward_",i), RBACK,
                    d,B*n,s("a",i),B*n,d,B*n,B,n);
            }

            op(s("transpose_activation_",i-1), TRANS,
                s("a",i-1),B*k,"",0,s("ta",i),B*k,B,k);

            op(s("weight_gradient_",i), MM,
                s("ta",i),B*k,d,B*n,s("dw",i),k*n,k,n,B);

            op(s("bias_gradient_",i), BGRAD,
                d,B*n,"",0,s("db",i),n,B,n);
        }

        for (int i = 1; i <= 3; i++) {
            int k = dims[i-1], n = dims[i];

            op(s("sgd_weights_",i), SGD,
                s("w",i),k*n,s("dw",i),k*n,
                s("w",i),k*n,1,k*n,0,.01f/B);

            op(s("sgd_biases_",i), SGD,
                s("b",i),n,s("db",i),n,
                s("b",i),n,1,n,0,.01f/B);
        }
    }

    void sync() {
        if (gpu) CK(cudaDeviceSynchronize());
    }

    double accuracy(const Data& d, vector<int> ids) {
        bool old = profiling;
        profiling = false;
        int correct = 0;

        for (int start = 0; start < (int)ids.size(); start += B) {
            input(d,ids,start);
            forward();

            auto* p = get("prob",B*10).read(false);

            for (int j = 0; j < B && start+j < (int)ids.size(); j++) {
                int best = 0;

                for (int k = 1; k < 10; k++)
                    if (val(p[j*10+k]) > val(p[j*10+best]))
                        best = k;

                correct += best == d.y[ids[start+j]];
            }
        }

        profiling = old;
        return double(correct)/ids.size();
    }

    void reset() {
        timings.clear();
        transfers.clear();
    }

    void profile() {
        ofstream f(o.profile);
        f << "node,ms,calls\n";

        for (auto& v : timings)
            f << v.first << ","
              << v.second.sum/v.second.count << ","
              << v.second.count << "\n";
    }
};

vector<int> ids(int n) {
    vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = i;
    return v;
}

template<class T>
void run(Options o) {
    Data train = o.synthetic ?
        fake(max(128,o.batch*4)) : load(o.dataset,true);

    Data test = o.synthetic ?
        fake(64) : load(o.dataset,false);

    auto order = ids(
        o.synthetic ? train.count : min(train.count,48000)
    );

    if (o.limit > 0 && o.limit < (int)order.size())
        order.resize(o.limit);

    if ((int)order.size() < o.batch)
        throw runtime_error("training set smaller than batch");

    mt19937 rng(o.seed);

    // Warm up the CUDA context without changing measured model weights.
    if (o.device != "CPU" || o.plan != "-") {
        Net<T> warm(o);
        warm.input(train,order,0);
        warm.forward();
        warm.backward();
        warm.sync();
    }

    Net<T> model(o);
    model.input(train,order,0);
    model.forward();
    model.sync();
    model.reset();

    double total = 0;
    int batches = 0;

    for (int e = 0; e < o.epochs; e++) {
        shuffle(order.begin(),order.end(),rng);
        auto t = Clock::now();

        for (int start = 0;
             start+o.batch <= (int)order.size();
             start += o.batch) {
            model.input(train,order,start);
            model.forward();
            model.backward();
            batches++;
        }

        model.sync();
        double elapsed = ms(t);
        total += elapsed;

        cout << "epoch " << e+1 << " ms=" << elapsed << "\n";
    }

    if (o.profile != "-") {
        model.profile();
        return;
    }

    auto measured = transfers;
    double acc = model.accuracy(test,ids(test.count));

    cout << "mean_epoch_ms=" << total/o.epochs
         << " test_accuracy=" << acc << "\n";

    if (o.out != "-") {
        ofstream f(o.out);

        f << "epoch_ms,batch_ms,test_accuracy,batches,"
          << "htod_bytes,dtoh_bytes,htod_calls,dtoh_calls\n";

        f << total/o.epochs << ","
          << total/batches << ","
          << acc << ","
          << batches << ","
          << measured["HtoD"].bytes << ","
          << measured["DtoH"].bytes << ","
          << measured["HtoD"].count << ","
          << measured["DtoH"].count << "\n";
    }
}

// Query the GPU actually executing the program.
void query() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p,0));

    cout << "{\"name\":\"" << p.name
         << "\",\"major\":" << p.major
         << ",\"minor\":" << p.minor
         << ",\"sm_count\":" << p.multiProcessorCount
         << ",\"warp_size\":" << p.warpSize
         << ",\"max_threads_per_block\":" << p.maxThreadsPerBlock
         << ",\"max_threads_per_sm\":" << p.maxThreadsPerMultiProcessor
         << ",\"registers_per_sm\":" << p.regsPerMultiprocessor
         << ",\"registers_per_block\":" << p.regsPerBlock
         << ",\"shared_memory_per_block\":" << p.sharedMemPerBlock
         << ",\"shared_memory_per_sm\":" << p.sharedMemPerMultiprocessor
         << ",\"l2_cache_bytes\":" << p.l2CacheSize
         << ",\"integrated\":" << (p.integrated ? "true" : "false")
         << "}\n";
}

template<class F>
void resource_row(
    const char* precision, const char* kind,
    int tile, int unroll, int threads, F kernel
) {
    cudaFuncAttributes a;
    CK(cudaFuncGetAttributes(&a,kernel));

    int active = 0;

    cudaError_t status =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active,kernel,threads,0
        );

    if (status != cudaSuccess) {
        active = 0;
        cudaGetLastError();
    }

    cout << precision << "," << kind << ","
         << tile << "," << unroll << "," << threads << ","
         << a.numRegs << "," << a.sharedSizeBytes << ","
         << a.maxThreadsPerBlock << "," << active << "\n";
}

template<class T, int S>
void tile_resources(const char* p) {
    resource_row(p,"two_d",S,0,S*S,two_d<T>);
    resource_row(p,"tiled",S,1,S*S,tiled<T,S,1>);
    resource_row(p,"tiled",S,4,S*S,tiled<T,S,4>);
}

template<class T>
void resources(const char* p) {
    for (int t : {32,64,128,192,256,320})
        resource_row(p,"linear",0,0,t,linear<T>);

    tile_resources<T,6>(p);
    tile_resources<T,8>(p);
    tile_resources<T,10>(p);
    tile_resources<T,12>(p);
    tile_resources<T,16>(p);
    tile_resources<T,20>(p);
    tile_resources<T,24>(p);
    tile_resources<T,32>(p);
}

void kernel_resources() {
    cout << "precision,kind,tile,unroll,threads,"
         << "registers_per_thread,shared_bytes,"
         << "max_threads_per_block,resident_blocks_per_sm\n";

    resources<float>("FP32");
    resources<__half>("FP16");
}

// Measure actual host/device communication costs.
void copybench() {
    cout << "bytes,htod_ms,dtoh_ms\n";

    for (int n : {
        40,128,1024,4096,16384,
        65536,100352,401408,1048576
    }) {
        vector<char> h(n);
        char* d;

        CK(cudaMalloc((void**)&d,n));
        CK(cudaMemcpy(d,h.data(),n,cudaMemcpyHostToDevice));

        auto t = Clock::now();

        for (int i = 0; i < 30; i++)
            CK(cudaMemcpy(d,h.data(),n,cudaMemcpyHostToDevice));

        double a = ms(t)/30;
        t = Clock::now();

        for (int i = 0; i < 30; i++)
            CK(cudaMemcpy(h.data(),d,n,cudaMemcpyDeviceToHost));

        cout << n << "," << a << "," << ms(t)/30 << "\n";

        CK(cudaFree(d));
    }
}

int main(int argc, char** argv) {
    try {
        Options o;

        for (int i = 1; i < argc; i++) {
            string a = argv[i];

            if (a == "--device-query") {
                query();
                return 0;
            }

            if (a == "--kernel-resources") {
                kernel_resources();
                return 0;
            }

            if (a == "--copy-bench") {
                copybench();
                return 0;
            }

            if (a == "--synthetic") {
                o.synthetic = true;
                continue;
            }

            if (i+1 == argc)
                throw runtime_error("missing argument: " + a);

            string v = argv[++i];

            if (a == "--device") o.device = v;
            else if (a == "--precision") o.precision = v;
            else if (a == "--plan") o.plan = v;
            else if (a == "--data") o.dataset = v;
            else if (a == "--profile") o.profile = v;
            else if (a == "--out") o.out = v;
            else if (a == "--batch") o.batch = stoi(v);
            else if (a == "--h1") o.h1 = stoi(v);
            else if (a == "--h2") o.h2 = stoi(v);
            else if (a == "--epochs") o.epochs = stoi(v);
            else if (a == "--tile") o.tile = stoi(v);
            else if (a == "--threads") o.threads = stoi(v);
            else if (a == "--unroll") o.unroll = stoi(v);
            else if (a == "--limit") o.limit = stoi(v);
            else throw runtime_error("unknown argument: " + a);
        }

        if (o.batch < 1 || o.h1 < 1 || o.h2 < 1 ||
            o.epochs < 1 || !valid_tile(o.tile) ||
            o.threads < 1 || o.threads > 1024 ||
            (o.unroll != 0 && o.unroll != 1 && o.unroll != 4) ||
            (o.device != "CPU" && o.device != "GPU"))
            throw runtime_error("invalid options");

        if (o.precision == "FP32")
            run<float>(o);
        else if (o.precision == "FP16")
            run<__half>(o);
        else
            throw runtime_error("invalid precision");

        return 0;
    }
    catch (exception& e) {
        cerr << e.what() << "\n";
        return 1;
    }
}