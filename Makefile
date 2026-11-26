NVCC  = nvcc
ARCH  = sm_75
FLAGS = -O2 -Iinclude
SRCS  = src/main.cu src/part_a.cu src/part_b.cu

gpu_crypto: $(SRCS) include/*.cuh include/parts.h
	$(NVCC) -arch=$(ARCH) $(FLAGS) $(SRCS) -o $@

run: gpu_crypto
	./gpu_crypto

clean:
	rm -f gpu_crypto

.PHONY: run clean
