CC     = gcc
CFLAGS = -O2 -Wall

NCCL_DIR = /opt/csg/spack/opt/spack/linux-debian13-x86_64/gcc-14.2.0/nccl-2.28.9-1-37shfdszxxfubxuo7tpfc4krxbz5h5qk
CUDA_DIR  = /opt/csg/spack/envs/maxim/.spack-env/._view/u2n3zytugwpw3mms2a26zlwgmdzama2r

INC = -I $(NCCL_DIR)/include -I $(CUDA_DIR)/include
LIB = -L $(NCCL_DIR)/lib  -lnccl \
      -L $(CUDA_DIR)/lib64 -lcudart \
      -Wl,-rpath,$(NCCL_DIR)/lib \
      -Wl,-rpath,$(CUDA_DIR)/lib64

ifdef USE_CUBLAS
CFLAGS += -DUSE_CUBLAS
LIB    += -lcublas
endif

TARGET = ./bin/overlap_bench

.PHONY: build
build: ./bin $(TARGET)

.PHONY: clean
clean:
	rm -f ./bin/*

.PHONY: rebuild
rebuild: clean build

./bin:
	mkdir -p ./bin

$(TARGET): ./src/overlap_bench.c | ./bin
	$(CC) $(CFLAGS) $^ $(INC) $(LIB) -o $@
