#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WARMUP_ITERS  3
#define TIMING_ITERS 20

static double measure_unidirectional(int rank, char *sbuf, char *rbuf,
                                     int nbytes)
{
    for (int i = 0; i < WARMUP_ITERS; i++) {
        if (rank == 0)
            MPI_Send(sbuf, nbytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
        else
            MPI_Recv(rbuf, nbytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < TIMING_ITERS; i++) {
        if (rank == 0)
            MPI_Send(sbuf, nbytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
        else
            MPI_Recv(rbuf, nbytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
    }
    double elapsed = MPI_Wtime() - t0;

    return (double)nbytes * TIMING_ITERS / elapsed / 1e9;
}

static double measure_bidirectional(int rank, char *sbuf, char *rbuf,
                                    int nbytes)
{
    MPI_Request reqs[2];

    for (int i = 0; i < WARMUP_ITERS; i++) {
        MPI_Irecv(rbuf, nbytes, MPI_BYTE, 1 - rank, 0, MPI_COMM_WORLD, &reqs[0]);
        MPI_Isend(sbuf, nbytes, MPI_BYTE, 1 - rank, 0, MPI_COMM_WORLD, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < TIMING_ITERS; i++) {
        MPI_Irecv(rbuf, nbytes, MPI_BYTE, 1 - rank, 0, MPI_COMM_WORLD, &reqs[0]);
        MPI_Isend(sbuf, nbytes, MPI_BYTE, 1 - rank, 0, MPI_COMM_WORLD, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
    }
    double elapsed = MPI_Wtime() - t0;

    /* both directions contribute simultaneously */
    return 2.0 * (double)nbytes * TIMING_ITERS / elapsed / 1e9;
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
        4096, 16384, 65536, 262144, 1048576, 4194304,
        16777216, 67108864, 268435456, 1073741824
    };
    const int nsizes = (int)(sizeof(msg_sizes) / sizeof(msg_sizes[0]));

    char *sbuf = malloc(msg_sizes[nsizes - 1]);
    char *rbuf = malloc(msg_sizes[nsizes - 1]);
    memset(sbuf, 1, msg_sizes[nsizes - 1]);
    memset(rbuf, 0, msg_sizes[nsizes - 1]);

    if (rank == 0)
        printf("bytes,unidirectional_GBs,bidirectional_GBs\n");

    for (int i = 0; i < nsizes; i++) {
        double uni = measure_unidirectional(rank, sbuf, rbuf, msg_sizes[i]);
        double bi  = measure_bidirectional(rank, sbuf, rbuf, msg_sizes[i]);
        if (rank == 0)
            printf("%d,%.3f,%.3f\n", msg_sizes[i], uni, bi);
    }

    free(sbuf);
    free(rbuf);
    MPI_Finalize();
    return 0;
}
