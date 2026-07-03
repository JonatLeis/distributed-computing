MPI_ROOT=$(MPI_HOME)
INC=-I $(MPI_ROOT)include
LIB=-L $(MPI_ROOT)lib
MPICC=mpicc
MPICC_FLAGS=-O2 -Wall

.PHONY: build
build: ./bin/ping_pong ./bin/bandwidth

.PHONY: clean
clean:
	rm -f ./bin/*

.PHONY: rebuild
rebuild: clean build

./bin:
	mkdir -p ./bin

./bin/ping_pong: ./src/ping_pong.c | ./bin
	$(MPICC) $(MPICC_FLAGS) $^ $(INC) $(LIB) -o $@

./bin/bandwidth: ./src/bandwidth.c | ./bin
	$(MPICC) $(MPICC_FLAGS) $^ $(INC) $(LIB) -o $@
