#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WARMUP_ITERS  5
#define TIMING_ITERS 50

typedef void (*bench_fn)(void *sbuf, void *rbuf, int count, int rank, int size);

/* ---------- collective wrappers ------------------------------------------ */

static void bench_bcast(void *sbuf, void *rbuf, int count, int rank, int size)
{
    (void)rbuf; (void)rank; (void)size;
    MPI_Bcast(sbuf, count, MPI_BYTE, 0, MPI_COMM_WORLD);
}

static void bench_reduce(void *sbuf, void *rbuf, int count, int rank, int size)
{
    (void)size;
    MPI_Reduce(sbuf, rbuf, count, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
}

static void bench_allreduce(void *sbuf, void *rbuf, int count,
                            int rank, int size)
{
    (void)rank; (void)size;
    MPI_Allreduce(sbuf, rbuf, count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
}

static void bench_scatter(void *sbuf, void *rbuf, int count, int rank, int size)
{
    /* root sends count/size elements to each rank; count must be divisible */
    int chunk = count / size;
    MPI_Scatter(sbuf, chunk, MPI_BYTE, rbuf, chunk, MPI_BYTE, 0,
                MPI_COMM_WORLD);
}

static void bench_gather(void *sbuf, void *rbuf, int count, int rank, int size)
{
    int chunk = count / size;
    MPI_Gather(sbuf, chunk, MPI_BYTE, rbuf, chunk, MPI_BYTE, 0,
               MPI_COMM_WORLD);
}

static void bench_allgather(void *sbuf, void *rbuf, int count,
                            int rank, int size)
{
    int chunk = count / size;
    MPI_Allgather(sbuf, chunk, MPI_BYTE, rbuf, chunk, MPI_BYTE,
                  MPI_COMM_WORLD);
}

static void bench_reduce_scatter(void *sbuf, void *rbuf, int count,
                                 int rank, int size)
{
    /* each rank receives count/size reduced floats */
    int chunk = count / size;
    int *recvcounts = malloc(size * sizeof(int));
    for (int i = 0; i < size; i++) recvcounts[i] = chunk;
    MPI_Reduce_scatter(sbuf, rbuf, recvcounts, MPI_FLOAT, MPI_SUM,
                       MPI_COMM_WORLD);
    free(recvcounts);
}

/* ---------- timing harness ----------------------------------------------- */

static void run_bench(const char *name, bench_fn fn,
                      void *sbuf, void *rbuf, int nbytes,
                      int rank, int size)
{
    int count = nbytes / sizeof(float);

    for (int i = 0; i < WARMUP_ITERS; i++)
        fn(sbuf, rbuf, count, rank, size);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < TIMING_ITERS; i++)
        fn(sbuf, rbuf, count, rank, size);
    double elapsed = MPI_Wtime() - t0;

    double lat_us  = elapsed / TIMING_ITERS * 1e6;
    double algbw   = (double)nbytes / (elapsed / TIMING_ITERS) / 1e9;

    if (rank == 0)
        printf("%s,%d,%.3f,%.3f\n", name, nbytes, lat_us, algbw);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    static const int msg_sizes[] = {
        128, 512, 2048, 8192, 32768, 131072, 524288,
        2097152, 8388608
    };
    const int nsizes = (int)(sizeof(msg_sizes) / sizeof(msg_sizes[0]));

    /* max send buffer = largest msg; recv buffer same size */
    int max_bytes = msg_sizes[nsizes - 1];

    /* use float buffers so MPI_SUM reduction is well-defined */
    float *sbuf = malloc(max_bytes);
    float *rbuf = malloc(max_bytes);
    for (int i = 0; i < max_bytes / (int)sizeof(float); i++)
        sbuf[i] = (float)rank + 1.0f;
    memset(rbuf, 0, max_bytes);

    if (rank == 0)
        printf("collective,bytes,latency_us,algbw_GBs\n");

    struct { const char *name; bench_fn fn; } ops[] = {
        { "Bcast",          bench_bcast          },
        { "Reduce",         bench_reduce         },
        { "Allreduce",      bench_allreduce      },
        { "Scatter",        bench_scatter        },
        { "Gather",         bench_gather         },
        { "Allgather",      bench_allgather      },
        { "Reduce_scatter", bench_reduce_scatter },
    };
    int nops = (int)(sizeof(ops) / sizeof(ops[0]));

    for (int op = 0; op < nops; op++) {
        for (int i = 0; i < nsizes; i++) {
            /* scatter/gather/reduce_scatter need msg_sizes divisible by size */
            if (msg_sizes[i] % (size * (int)sizeof(float)) != 0)
                continue;
            run_bench(ops[op].name, ops[op].fn,
                      sbuf, rbuf, msg_sizes[i], rank, size);
        }
    }

    free(sbuf);
    free(rbuf);
    MPI_Finalize();
    return 0;
}
