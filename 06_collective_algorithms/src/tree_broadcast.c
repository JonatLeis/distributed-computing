#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WARMUP_ITERS  5
#define TIMING_ITERS 50

/* Binomial-tree broadcast:
 * Rank 0 is the root.  At step d (d = log2(P)-1 down to 0) every rank
 * that already holds the data sends to rank + 2^d (if in range).
 */
static void binom_bcast(void *buf, int nbytes, int rank, int size)
{
    int mask = 1;
    while (mask < size) {
        if (rank & mask) {
            /* I receive from rank ^ mask (my parent at this level) */
            int src = rank ^ mask;
            MPI_Recv(buf, nbytes, MPI_BYTE, src, 0, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            break;
        } else {
            int dst = rank | mask;
            if (dst < size)
                MPI_Send(buf, nbytes, MPI_BYTE, dst, 0, MPI_COMM_WORLD);
        }
        mask <<= 1;
    }
}

static double bench_tree(void *buf, int nbytes, int rank, int size)
{
    for (int i = 0; i < WARMUP_ITERS; i++) {
        if (rank == 0) memset(buf, 1, nbytes);
        binom_bcast(buf, nbytes, rank, size);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < TIMING_ITERS; i++) {
        if (rank == 0) memset(buf, 1, nbytes);
        binom_bcast(buf, nbytes, rank, size);
    }
    return (MPI_Wtime() - t0) / TIMING_ITERS * 1e6;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    static const int msg_sizes[] = {
        8, 32, 128, 512, 2048, 8192, 32768, 131072,
        524288, 2097152, 8388608, 33554432
    };
    const int nsizes = (int)(sizeof(msg_sizes) / sizeof(msg_sizes[0]));

    char *buf = malloc(msg_sizes[nsizes - 1]);

    if (rank == 0)
        printf("bytes,tree_lat_us\n");

    for (int i = 0; i < nsizes; i++) {
        double lat = bench_tree(buf, msg_sizes[i], rank, size);
        if (rank == 0)
            printf("%d,%.3f\n", msg_sizes[i], lat);
    }

    free(buf);
    MPI_Finalize();
    return 0;
}
