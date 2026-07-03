MPI_ROOT=$(MPI_HOME)
INC=-I $(MPI_ROOT)include
LIB=-L $(MPI_ROOT)lib -lm
MPICC=mpicc
MPICC_FLAGS=-O2 -Wall

.PHONY: build
build: ./bin/ring_allreduce

.PHONY: clean
clean:
	rm -f ./bin/*

.PHONY: rebuild
rebuild: clean build

./bin:
	mkdir -p ./bin

./bin/ring_allreduce: ./src/ring_allreduce.c | ./bin
	$(MPICC) $(MPICC_FLAGS) $^ $(INC) $(LIB) -o $@
