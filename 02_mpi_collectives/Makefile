MPI_ROOT=$(MPI_HOME)
INC=-I $(MPI_ROOT)include
LIB=-L $(MPI_ROOT)lib
MPICC=mpicc
MPICC_FLAGS=-O2 -Wall

.PHONY: build
build: ./bin/collectives_bench

.PHONY: clean
clean:
	rm -f ./bin/*

.PHONY: rebuild
rebuild: clean build

./bin:
	mkdir -p ./bin

./bin/collectives_bench: ./src/collectives_bench.c | ./bin
	$(MPICC) $(MPICC_FLAGS) $^ $(INC) $(LIB) -o $@
