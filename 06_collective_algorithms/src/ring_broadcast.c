#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WARMUP_ITERS  5
#define TIMING_ITERS 50

/* Simple ring broadcast: root → rank+1 → rank+2 → … → rank P-1 */
static void ring_bcast(void *buf, int nbytes, int rank, int size)
{
    int prev = (rank - 1 + size) % size;
    int next = (rank + 1) % size;

    if (rank == 0) {
        MPI_Send(buf, nbytes, MPI_BYTE, next, 0, MPI_COMM_WORLD);
    } else {
        MPI_Recv(buf, nbytes, MPI_BYTE, prev, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        if (rank != size - 1)
            MPI_Send(buf, nbytes, MPI_BYTE, next, 0, MPI_COMM_WORLD);
    }
}

/* Binomial-tree broadcast (duplicated here so both can run from one binary) */
static void binom_bcast(void *buf, int nbytes, int rank, int size)
{
    int mask = 1;
    while (mask < size) {
        if (rank & mask) {
            MPI_Recv(buf, nbytes, MPI_BYTE, rank ^ mask, 0, MPI_COMM_WORLD,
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

static double bench(void (*fn)(void *, int, int, int),
                    void *buf, int nbytes, int rank, int size)
{
    for (int i = 0; i < WARMUP_ITERS; i++) {
        if (rank == 0) memset(buf, 1, nbytes);
        fn(buf, nbytes, rank, size);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < TIMING_ITERS; i++) {
        if (rank == 0) memset(buf, 1, nbytes);
        fn(buf, nbytes, rank, size);
    }
    return (MPI_Wtime() - t0) / TIMING_ITERS * 1e6;
}

/* Alpha-beta model: predicted crossover message size (bytes)
 * tree:  log2(P)   × α + log2(P)   × n × β
 * ring:  (P-1)     × α + (P-1)     × n × β
 * crossover: log2(P) × α + log2(P) × n × β = (P-1) × α + (P-1) × n × β
 * → n = α × (P - 1 - log2P) / (β × (log2P - (P-1)))  — negative for P>2
 * For P > 2, tree is always better in latency; ring never crosses over in
 * raw latency.  Pipeline-ring can cross over for bandwidth; shown in README.
 */
static void print_alphabeta_model(int size, double alpha_us, double beta_ns_per_byte)
{
    double log2P  = log2((double)size);
    double tree_latency_us = log2P * alpha_us;
    double ring_latency_us = (size - 1) * alpha_us;
    /* For a 1 MB message: */
    long n = 1048576L;
    double tree_time_us = log2P * alpha_us + log2P * n * beta_ns_per_byte / 1e3;
    double ring_time_us = (size - 1) * alpha_us + (size - 1) * n * beta_ns_per_byte / 1e3;
    fprintf(stderr,
            "# alpha-beta model (P=%d, alpha=%.1f us, beta=%.2f ns/B):\n"
            "#   tree latency (zero-byte):  %.1f us\n"
            "#   ring latency (zero-byte):  %.1f us\n"
            "#   tree time (1 MB):          %.1f us\n"
            "#   ring time (1 MB):          %.1f us\n",
            size, alpha_us, beta_ns_per_byte,
            tree_latency_us, ring_latency_us, tree_time_us, ring_time_us);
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

    /* Estimate α from the 8-byte latency of binom_bcast */
    {
        double alpha_us = bench(binom_bcast, buf, 8, rank, size);
        /* Estimate β using the gradient between two large-message points */
        double t1 = bench(binom_bcast, buf, 1048576,  rank, size);
        double t2 = bench(binom_bcast, buf, 33554432, rank, size);
        double log2P = log2((double)size);
        double beta_ns = (t2 - t1) / ((33554432.0 - 1048576.0) * log2P) * 1e3;
        if (rank == 0)
            print_alphabeta_model(size, alpha_us, beta_ns);
    }

    if (rank == 0)
        printf("bytes,ring_lat_us,tree_lat_us,faster\n");

    for (int i = 0; i < nsizes; i++) {
        double ring_lat = bench(ring_bcast,  buf, msg_sizes[i], rank, size);
        double tree_lat = bench(binom_bcast, buf, msg_sizes[i], rank, size);
        if (rank == 0)
            printf("%d,%.3f,%.3f,%s\n",
                   msg_sizes[i], ring_lat, tree_lat,
                   (tree_lat < ring_lat) ? "tree" : "ring");
    }

    free(buf);
    MPI_Finalize();
    return 0;
}
