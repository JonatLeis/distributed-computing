#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WARMUP_ITERS  5
#define TIMING_ITERS 100

static void pingpong(int rank, char *buf, int nbytes, double *lat_us)
{
    double elapsed = 0.0;

    for (int i = 0; i < WARMUP_ITERS; i++) {
        if (rank == 0) {
            MPI_Send(buf, nbytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
            MPI_Recv(buf, nbytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else {
            MPI_Recv(buf, nbytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Send(buf, nbytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < TIMING_ITERS; i++) {
        double t0 = MPI_Wtime();
        if (rank == 0) {
            MPI_Send(buf, nbytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
            MPI_Recv(buf, nbytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else {
            MPI_Recv(buf, nbytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Send(buf, nbytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD);
        }
        elapsed += MPI_Wtime() - t0;
    }

    /* half the round-trip = one-way latency */
    *lat_us = elapsed / TIMING_ITERS * 1e6 / 2.0;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 2) {
        if (rank == 0) fprintf(stderr, "error: requires exactly 2 processes\n");
        MPI_Finalize();
        return 1;
    }

    static const int msg_sizes[] = {
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
        1024, 4096, 16384, 65536, 262144, 1048576,
        4194304, 16777216, 67108864
    };
    const int nsizes = (int)(sizeof(msg_sizes) / sizeof(msg_sizes[0]));

    char *buf = calloc(msg_sizes[nsizes - 1], 1);

    if (rank == 0)
        printf("bytes,latency_us\n");

    for (int i = 0; i < nsizes; i++) {
        double lat;
        pingpong(rank, buf, msg_sizes[i], &lat);
        if (rank == 0)
            printf("%d,%.3f\n", msg_sizes[i], lat);
    }

    free(buf);
    MPI_Finalize();
    return 0;
}
