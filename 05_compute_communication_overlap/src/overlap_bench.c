#include <cuda_runtime.h>
#include <nccl.h>

#ifdef USE_CUBLAS
#include <cublas_v2.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define WARMUP_ITERS  5
#define TIMING_ITERS 20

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

#ifdef USE_CUBLAS
#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t _s = (call);                                             \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "cuBLAS error %s:%d: status=%d\n",                 \
                    __FILE__, __LINE__, (int)_s);                               \
            exit(1);                                                            \
        }                                                                       \
    } while (0)
#endif

/* ── rank bootstrap (SLURM env vars, no MPI) ────────────────────────────── */

static int get_env_int(const char *name, int fallback)
{
    const char *s = getenv(name);
    return s ? atoi(s) : fallback;
}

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
        fflush(f);
        fsync(fileno(f));   /* flush to storage before rename makes file visible */
        fclose(f);
        rename(tmp, path);
    } else {
        /* Retry both fopen and fread: the file may appear but be empty for a
         * brief window on filesystems where rename visibility precedes write
         * visibility (e.g. NFS, some tmpfs configurations). */
        while (1) {
            FILE *f = fopen(path, "rb");
            if (f) {
                int ok = (fread(id, sizeof(*id), 1, f) == 1);
                fclose(f);
                if (ok) break;
            }
            usleep(5000);
        }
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

/* ── compute workload ───────────────────────────────────────────────────── */

#ifdef USE_CUBLAS
static cublasHandle_t g_cublas;

static void compute_work(float *A, float *B, float *C, int N,
                         cudaStream_t stream)
{
    CUBLAS_CHECK(cublasSetStream(g_cublas, stream));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N, &alpha, A, N, B, N, &beta, C, N));
}
#else
static void compute_work(float *A, float *B, float *C, int N,
                         cudaStream_t stream)
{
    (void)B;
    CUDA_CHECK(cudaMemcpyAsync(C, A, (size_t)N * N * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
}
#endif

/* ── timing ─────────────────────────────────────────────────────────────── */

static double event_ms(cudaEvent_t a, cudaEvent_t b)
{
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return (double)ms;
}

/* Max latency across all ranks via NCCL allreduce — replaces MPI_Allreduce */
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

/* ── main ───────────────────────────────────────────────────────────────── */

int main(int argc, char **argv)
{
    (void)argc; (void)argv;

    int rank   = get_env_int("SLURM_PROCID", 0);
    int nranks = get_env_int("SLURM_NTASKS", 1);

    if (nranks < 2) {
        if (rank == 0) fprintf(stderr, "error: need at least 2 tasks\n");
        return 1;
    }

    /* All GPUs visible; select the one that belongs to this rank */
    CUDA_CHECK(cudaSetDevice(rank));

    ncclUniqueId nccl_id;
    broadcast_nccl_id(&nccl_id, rank);

    ncclComm_t comm;
    NCCL_CHECK(ncclCommInitRank(&comm, nranks, nccl_id, rank));

    cleanup_nccl_id(rank);

    cudaStream_t compute_stream, nccl_stream;
    CUDA_CHECK(cudaStreamCreate(&compute_stream));
    CUDA_CHECK(cudaStreamCreate(&nccl_stream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

#ifdef USE_CUBLAS
    CUBLAS_CHECK(cublasCreate(&g_cublas));
    if (rank == 0) fprintf(stderr, "# compute workload: cuBLAS SGEMM\n");
#else
    if (rank == 0) fprintf(stderr, "# compute workload: cudaMemcpy D2D\n");
#endif

    /* compute_reps: back-to-back SGEMM calls per AllReduce, simulating
     * gradient buckets. Higher reps → compute dominates → more headroom
     * for overlap speedup. */
    static const int  comp_reps[] = { 1, 2, 4 };
    static const int  gemm_N[]    = { 1024, 2048, 4096 };
    static const long ar_elems[]  = { 1048576L, 4194304L, 16777216L, 67108864L };
    const int nReps = (int)(sizeof(comp_reps) / sizeof(comp_reps[0]));
    const int nN    = (int)(sizeof(gemm_N)    / sizeof(gemm_N[0]));
    const int nAR   = (int)(sizeof(ar_elems)  / sizeof(ar_elems[0]));

    int  max_N  = gemm_N[nN - 1];
    long max_ar = ar_elems[nAR - 1];

    float *dA, *dB, *dC, *d_grad;
    CUDA_CHECK(cudaMalloc((void **)&dA,     (long)max_N * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&dB,     (long)max_N * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&dC,     (long)max_N * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_grad, max_ar * sizeof(float)));
    CUDA_CHECK(cudaMemset(dA,     1, (long)max_N * max_N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dB,     1, (long)max_N * max_N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dC,     0, (long)max_N * max_N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_grad, 0, max_ar * sizeof(float)));

    if (rank == 0)
#ifdef USE_CUBLAS
        printf("compute_work,ar_bytes,compute_reps,serial_ms,overlap_ms,speedup_x\n");
#else
        printf("compute_work_memcpy,ar_bytes,compute_reps,serial_ms,overlap_ms,speedup_x\n");
#endif

    for (int ri = 0; ri < nReps; ri++) {
        int creps = comp_reps[ri];

        for (int ni = 0; ni < nN; ni++) {
            int N = gemm_N[ni];
            for (int ai = 0; ai < nAR; ai++) {
                long nelems = ar_elems[ai];
                long nbytes = nelems * (long)sizeof(float);
                if (nelems % nranks != 0) continue;

                /* warmup */
                for (int w = 0; w < WARMUP_ITERS; w++) {
                    NCCL_CHECK(ncclAllReduce(d_grad, d_grad, nelems,
                                             ncclFloat, ncclSum, comm, compute_stream));
                    for (int r = 0; r < creps; r++)
                        compute_work(dA, dB, dC, N, compute_stream);
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                }

                /* --- serial: AllReduce then compute on the same stream --- */
                CUDA_CHECK(cudaEventRecord(ev0, compute_stream));
                for (int t = 0; t < TIMING_ITERS; t++) {
                    NCCL_CHECK(ncclAllReduce(d_grad, d_grad, nelems,
                                             ncclFloat, ncclSum, comm, compute_stream));
                    for (int r = 0; r < creps; r++)
                        compute_work(dA, dB, dC, N, compute_stream);
                }
                CUDA_CHECK(cudaEventRecord(ev1, compute_stream));
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                double serial_ms = allmax_ms(event_ms(ev0, ev1) / TIMING_ITERS,
                                             comm, compute_stream);

                /* --- overlap: AllReduce on nccl_stream, compute on compute_stream */
                CUDA_CHECK(cudaEventRecord(ev0, compute_stream));
                for (int t = 0; t < TIMING_ITERS; t++) {
                    /* Launch both before syncing — GPU scheduler runs them
                     * concurrently when they target independent hardware units */
                    NCCL_CHECK(ncclAllReduce(d_grad, d_grad, nelems,
                                             ncclFloat, ncclSum, comm, nccl_stream));
                    for (int r = 0; r < creps; r++)
                        compute_work(dA, dB, dC, N, compute_stream);
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                    CUDA_CHECK(cudaStreamSynchronize(nccl_stream));
                }
                CUDA_CHECK(cudaEventRecord(ev1, compute_stream));
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                double overlap_ms = allmax_ms(event_ms(ev0, ev1) / TIMING_ITERS,
                                              comm, compute_stream);

                if (rank == 0) {
                    printf("%d,%ld,%d,%.2f,%.2f,%.2fx\n",
                           N, nbytes, creps, serial_ms, overlap_ms,
                           serial_ms / overlap_ms);
                    fflush(stdout);
                }
            }
        }
    }

#ifdef USE_CUBLAS
    CUBLAS_CHECK(cublasDestroy(g_cublas));
#endif
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(d_grad));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(compute_stream));
    CUDA_CHECK(cudaStreamDestroy(nccl_stream));
    NCCL_CHECK(ncclCommDestroy(comm));
    return 0;
}
