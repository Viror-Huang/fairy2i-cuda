CXX ?= g++
NVCC ?= nvcc
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
CUDA_ARCH ?= 90
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(CUDA_ARCH) -lineinfo --ptxas-options=-v

.PHONY: all cpu-test clean

all: phase_gemv_cpu phase_gemv_lab phase_runtime_lab phase_scheduler_lab

phase_gemv_cpu: phase_gemv_cpu.cpp phase_gemv_common.hpp
	$(CXX) $(CXXFLAGS) -o $@ phase_gemv_cpu.cpp

phase_gemv_lab: phase_gemv.cu phase_gemv_common.hpp
	$(NVCC) $(NVCCFLAGS) -o $@ phase_gemv.cu

phase_runtime_lab: phase_runtime.cu phase_gemv.cu phase_gemv_common.hpp
	$(NVCC) $(NVCCFLAGS) -o $@ phase_runtime.cu

phase_scheduler_lab: phase_scheduler.cu phase_gemv.cu phase_gemv_common.hpp
	$(NVCC) $(NVCCFLAGS) -o $@ phase_scheduler.cu

cpu-test: phase_gemv_cpu
	./phase_gemv_cpu

clean:
	rm -f phase_gemv_cpu phase_gemv_lab phase_runtime_lab phase_scheduler_lab
