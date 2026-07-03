MPI_ROOT=$(MPI_HOME)
INC=-I $(MPI_ROOT)include
LIB=-L $(MPI_ROOT)lib -lm
MPICC=mpicc
MPICC_FLAGS=-O2 -Wall

.PHONY: build
build: ./bin/tree_broadcast ./bin/ring_broadcast

.PHONY: clean
clean:
	rm -f ./bin/*

.PHONY: rebuild
rebuild: clean build

./bin:
	mkdir -p ./bin

./bin/tree_broadcast: ./src/tree_broadcast.c | ./bin
	$(MPICC) $(MPICC_FLAGS) $^ $(INC) $(LIB) -o $@

./bin/ring_broadcast: ./src/ring_broadcast.c | ./bin
	$(MPICC) $(MPICC_FLAGS) $^ $(INC) $(LIB) -o $@
