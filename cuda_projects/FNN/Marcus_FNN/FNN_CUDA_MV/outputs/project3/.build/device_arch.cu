#include <cuda_runtime.h>
#include <cstdio>
int main() {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return 1;
    printf("%d%d", p.major, p.minor);
}
