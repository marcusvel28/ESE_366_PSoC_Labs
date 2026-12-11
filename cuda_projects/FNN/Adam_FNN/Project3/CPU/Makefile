# Project 3 build file (Jetson Orin Nano, compute capability 8.7)
#
#   make                       GPU + CPU builds for MNIST and CIFAR (plain, as in Project 2)
#   make PROFILE=1             adds -DNODE_TIMING -DUSE_NVTX (per-node times -> node_times.csv)
#   make BS=32 UNROLL=8        tile size and unroll factor
#   make HIDDEN=128 BATCH=200  matrix sizes for Activity 6
#   make FAST=1                __expf/__logf on the SFUs (GPU) and -ffast-math (CPU)
#   make clean
#
# Change parameters -> run "make clean" first, so every object is rebuilt with them.

NVCC      ?= nvcc
CXX       ?= g++
ARCH      ?= sm_87

DEFS :=
ifdef BS
DEFS += -DBLOCK_SIZE=$(BS)
endif
ifdef UNROLL
DEFS += -DUNROLL=$(UNROLL)
endif
ifdef HIDDEN
DEFS += -DHIDDEN=$(HIDDEN)
endif
ifdef BATCH
DEFS += -DBATCH=$(BATCH)
endif
ifdef EPOCHS
DEFS += -DEPOCHS=$(EPOCHS)
endif
ifdef FAST
DEFS += -DFAST_MATH
CPUFAST := -ffast-math
endif
ifdef PROFILE
DEFS += -DNODE_TIMING -DUSE_NVTX
endif

NVFLAGS  := -O3 -arch=$(ARCH) $(DEFS)
CXXFLAGS := -O3 -mcpu=native $(CPUFAST) $(filter-out -DBLOCK_SIZE=% -DUNROLL=% -DNODE_TIMING -DUSE_NVTX,$(DEFS))

GPU_SRC := neural_network.cu matrix_operations.cu node_timing.cu

all: gpu_mnist gpu_cifar cpu_mnist cpu_cifar cpu_mnist_omp cpu_cifar_omp

gpu_mnist: main_MNIST.cu $(GPU_SRC) *.cuh
	$(NVCC) $(NVFLAGS) main_MNIST.cu $(GPU_SRC) -o $@ -ldl

gpu_cifar: main_CIFAR.cu $(GPU_SRC) *.cuh
	$(NVCC) $(NVFLAGS) main_CIFAR.cu $(GPU_SRC) -o $@ -ldl

cpu_mnist: cpu_fnn.cpp
	$(CXX) $(CXXFLAGS) cpu_fnn.cpp -o $@

cpu_cifar: cpu_fnn.cpp
	$(CXX) $(CXXFLAGS) -DCIFAR cpu_fnn.cpp -o $@

cpu_mnist_omp: cpu_fnn.cpp
	$(CXX) $(CXXFLAGS) -fopenmp cpu_fnn.cpp -o $@

cpu_cifar_omp: cpu_fnn.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -DCIFAR cpu_fnn.cpp -o $@

clean:
	rm -f gpu_mnist gpu_cifar cpu_mnist cpu_cifar cpu_mnist_omp cpu_cifar_omp

.PHONY: all clean
