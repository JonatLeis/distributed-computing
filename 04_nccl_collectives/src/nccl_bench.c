#include <cuda_runtime.h>
#include <nccl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define WARMUP_ITERS  5
#define TIMING_ITERS 20

#ifndef PEAK_BW_GBS
#define PEAK_BW_GBS 200.0
#endif

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d — %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define NCCL_CHECK(call)                                                        \
    do {                                                                        \
        ncclResult_t _r = (call);                                               \
        if (_r != ncclSuccess) {                                                \
            fprintf(stderr, "NCCL error %s:%d — %s\n",                         \
                    __FILE__, __LINE__, ncclGetErrorString(_r));                \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/* ── rank bootstrap (SLURM env vars, no MPI) ────────────────────────────── */

static int get_env_int(const char *name, int fallback)
{
    const char *s = getenv(name);
    return s ? atoi(s) : fallback;
}

/* Rank 0 writes ncclUniqueId atomically via rename; others poll for the file.
 * rename() is atomic on local POSIX filesystems, so readers never see partial
 * data — they either get NULL from fopen (not yet written) or the full id.   */
static void broadcast_nccl_id(ncclUniqueId *id, int rank)
{
    char path[320], tmp[336];
    snprintf(path, sizeof(path), "/tmp/nccl_uid_%s_%s",
             getenv("SLURM_JOBID")   ? getenv("SLURM_JOBID")   : "local",
             getenv("SLURM_STEP_ID") ? getenv("SLURM_STEP_ID") : "0");
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);

    if (rank == 0) {
        NCCL_CHECK(ncclGetUniqueId(id));
        FILE *f = fopen(tmp, "wb");
        if (!f) { perror("fopen nccl_uid.tmp"); exit(1); }
        fwrite(id, sizeof(*id), 1, f);
        fclose(f);
        rename(tmp, path);
    } else {
        FILE *f = NULL;
        while ((f = fopen(path, "rb")) == NULL)
            usleep(5000);
        if (fread(id, sizeof(*id), 1, f) != 1) {
            fprintf(stderr, "error: short read on nccl_uid file\n"); exit(1);
        }
        fclose(f);
    }
}

static void cleanup_nccl_id(int rank)
{
    if (rank != 0) return;
    char path[320];
    snprintf(path, sizeof(path), "/tmp/nccl_uid_%s_%s",
             getenv("SLURM_JOBID")   ? getenv("SLURM_JOBID")   : "local",
             getenv("SLURM_STEP_ID") ? getenv("SLURM_STEP_ID") : "0");
    unlink(path);
}

/* ── timing helpers ─────────────────────────────────────────────────────── */

static double event_ms(cudaEvent_t a, cudaEvent_t b)
{
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return (double)ms;
}

/* Max latency across all ranks via a NCCL allreduce — replaces MPI_Allreduce */
static double allmax_ms(double local_ms, ncclComm_t comm, cudaStream_t stream)
{
    float h_in = (float)local_ms, h_out;
    float *d_buf;
    CUDA_CHECK(cudaMalloc((void **)&d_buf, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_buf, &h_in, sizeof(float), cudaMemcpyHostToDevice));
    NCCL_CHECK(ncclAllReduce(d_buf, d_buf, 1, ncclFloat, ncclMax, comm, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&h_out, d_buf, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_buf));
    return (double)h_out;
}

/* ── busbw factor ───────────────────────────────────────────────────────── */

static double busbw(long nbytes, int nranks, double time_ms, double factor)
{
    double algbw = (double)nbytes / (time_ms * 1e-3) / 1e9;
    return algbw * factor;
}

/* ── benchmark functions ────────────────────────────────────────────────── */

static void bench_allreduce(float *d_buf, long nelems, ncclComm_t comm,
                            cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
                            int rank, int nranks, long nbytes)
{
    for (int w = 0; w < WARMUP_ITERS; w++)
        NCCL_CHECK(ncclAllReduce(d_buf, d_buf, nelems, ncclFloat, ncclSum,
                                 comm, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int t = 0; t < TIMING_ITERS; t++)
        NCCL_CHECK(ncclAllReduce(d_buf, d_buf, nelems, ncclFloat, ncclSum,
                                 comm, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double ms  = allmax_ms(event_ms(ev0, ev1) / TIMING_ITERS, comm, stream);
    double bwf = 2.0 * (nranks - 1.0) / nranks;
    if (rank == 0)
        printf("AllReduce,%d,%ld,%.3f,%.3f,%.1f\n",
               nranks, nbytes,
               (double)nbytes / (ms * 1e-3) / 1e9,
               busbw(nbytes, nranks, ms, bwf),
               busbw(nbytes, nranks, ms, bwf) / PEAK_BW_GBS * 100.0);
}

static void bench_allgather(float *d_buf, float *d_recv, long chunk_elems,
                            long total_bytes, ncclComm_t comm,
                            cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
                            int rank, int nranks)
{
    for (int w = 0; w < WARMUP_ITERS; w++)
        NCCL_CHECK(ncclAllGather(d_buf, d_recv, chunk_elems, ncclFloat,
                                 comm, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int t = 0; t < TIMING_ITERS; t++)
        NCCL_CHECK(ncclAllGather(d_buf, d_recv, chunk_elems, ncclFloat,
                                 comm, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double ms  = allmax_ms(event_ms(ev0, ev1) / TIMING_ITERS, comm, stream);
    double bwf = (nranks - 1.0) / nranks;
    if (rank == 0)
        printf("AllGather,%d,%ld,%.3f,%.3f,%.1f\n",
               nranks, total_bytes,
               (double)total_bytes / (ms * 1e-3) / 1e9,
               busbw(total_bytes, nranks, ms, bwf),
               busbw(total_bytes, nranks, ms, bwf) / PEAK_BW_GBS * 100.0);
}

static void bench_reduce_scatter(float *d_buf, float *d_recv, long chunk_elems,
                                 long total_bytes, ncclComm_t comm,
                                 cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
                                 int rank, int nranks)
{
    for (int w = 0; w < WARMUP_ITERS; w++)
        NCCL_CHECK(ncclReduceScatter(d_buf, d_recv, chunk_elems, ncclFloat,
                                     ncclSum, comm, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int t = 0; t < TIMING_ITERS; t++)
        NCCL_CHECK(ncclReduceScatter(d_buf, d_recv, chunk_elems, ncclFloat,
                                     ncclSum, comm, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double ms  = allmax_ms(event_ms(ev0, ev1) / TIMING_ITERS, comm, stream);
    double bwf = (nranks - 1.0) / nranks;
    if (rank == 0)
        printf("ReduceScatter,%d,%ld,%.3f,%.3f,%.1f\n",
               nranks, total_bytes,
               (double)total_bytes / (ms * 1e-3) / 1e9,
               busbw(total_bytes, nranks, ms, bwf),
               busbw(total_bytes, nranks, ms, bwf) / PEAK_BW_GBS * 100.0);
}

static void bench_broadcast(float *d_buf, long nelems, long nbytes,
                            ncclComm_t comm, cudaStream_t stream,
                            cudaEvent_t ev0, cudaEvent_t ev1,
                            int rank, int nranks)
{
    for (int w = 0; w < WARMUP_ITERS; w++)
        NCCL_CHECK(ncclBroadcast(d_buf, d_buf, nelems, ncclFloat, 0,
                                 comm, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int t = 0; t < TIMING_ITERS; t++)
        NCCL_CHECK(ncclBroadcast(d_buf, d_buf, nelems, ncclFloat, 0,
                                 comm, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double ms  = allmax_ms(event_ms(ev0, ev1) / TIMING_ITERS, comm, stream);
    double bwf = (nranks - 1.0) / nranks;
    if (rank == 0)
        printf("Broadcast,%d,%ld,%.3f,%.3f,%.1f\n",
               nranks, nbytes,
               (double)nbytes / (ms * 1e-3) / 1e9,
               busbw(nbytes, nranks, ms, bwf),
               busbw(nbytes, nranks, ms, bwf) / PEAK_BW_GBS * 100.0);
}

/* ── main ───────────────────────────────────────────────────────────────── */

int main(int argc, char **argv)
{
    (void)argc; (void)argv;

    int rank   = get_env_int("SLURM_PROCID", 0);
    int nranks = get_env_int("SLURM_NTASKS", 1);

    if (nranks < 2) {
        if (rank == 0) fprintf(stderr, "error: need at least 2 tasks (= 2 GPUs)\n");
        return 1;
    }

    /* SLURM sets CUDA_VISIBLE_DEVICES to the single GPU assigned to this task */
    CUDA_CHECK(cudaSetDevice(0));

    ncclUniqueId nccl_id;
    broadcast_nccl_id(&nccl_id, rank);

    ncclComm_t   comm;
    cudaStream_t stream;
    NCCL_CHECK(ncclCommInitRank(&comm, nranks, nccl_id, rank));
    CUDA_CHECK(cudaStreamCreate(&stream));

    /* Safe to remove the file once all ranks have called ncclCommInitRank */
    cleanup_nccl_id(rank);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    static const long nelems_list[] = {
        1024L, 4096L, 16384L, 65536L, 262144L, 1048576L,
        4194304L, 16777216L, 67108864L, 268435456L
    };
    const int nsizes   = (int)(sizeof(nelems_list) / sizeof(nelems_list[0]));
    long      max_elems = nelems_list[nsizes - 1];

    float *d_buf, *d_recv;
    CUDA_CHECK(cudaMalloc((void **)&d_buf,  max_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_recv, max_elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_buf,  1, max_elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_recv, 0, max_elems * sizeof(float)));

    if (rank == 0)
        printf("collective,nranks,bytes,algbw_GBs,busbw_GBs,busbw_pct\n");

    for (int s = 0; s < nsizes; s++) {
        long nelems = nelems_list[s];
        long nbytes = nelems * (long)sizeof(float);
        if (nelems % nranks != 0) continue;
        long chunk  = nelems / nranks;

        bench_allreduce     (d_buf, nelems, comm, stream, ev0, ev1,
                             rank, nranks, nbytes);
        bench_allgather     (d_buf, d_recv, chunk, nbytes, comm, stream,
                             ev0, ev1, rank, nranks);
        bench_reduce_scatter(d_buf, d_recv, chunk, nbytes, comm, stream,
                             ev0, ev1, rank, nranks);
        bench_broadcast     (d_buf, nelems, nbytes, comm, stream,
                             ev0, ev1, rank, nranks);
    }

    CUDA_CHECK(cudaFree(d_buf));
    CUDA_CHECK(cudaFree(d_recv));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    NCCL_CHECK(ncclCommDestroy(comm));
    return 0;
}
