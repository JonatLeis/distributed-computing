#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WARMUP_ITERS  3
#define TIMING_ITERS 20
#define MAX_ABS_ERR  1e-3f

/* ---------- ring AllReduce ------------------------------------------------ */

static void ring_allreduce(float *data, int nelems, int rank, int size)
{
    /* chunk boundaries — last chunk absorbs the remainder */
    int base_chunk = nelems / size;

    float *recv_buf = malloc(base_chunk * sizeof(float));

    int left  = (rank - 1 + size) % size;
    int right = (rank + 1) % size;

    /* --- Phase 1: ReduceScatter ------------------------------------------ */
    for (int step = 0; step < size - 1; step++) {
        /* chunk index we are sending this step */
        int send_chunk = (rank - step + size) % size;
        int recv_chunk = (rank - step - 1 + size) % size;

        int send_offset = send_chunk * base_chunk;
        int recv_offset = recv_chunk * base_chunk;
        /* last chunk may be larger if nelems % size != 0 */
        int send_count  = (send_chunk == size - 1)
                          ? nelems - send_offset : base_chunk;
        int recv_count  = (recv_chunk == size - 1)
                          ? nelems - recv_offset : base_chunk;

        MPI_Sendrecv(data + send_offset, send_count, MPI_FLOAT, right, step,
                     recv_buf,           recv_count, MPI_FLOAT, left,  step,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        /* accumulate into the receive slot */
        for (int i = 0; i < recv_count; i++)
            data[recv_offset + i] += recv_buf[i];
    }

    /* --- Phase 2: AllGather ---------------------------------------------- */
    for (int step = 0; step < size - 1; step++) {
        int send_chunk  = (rank - step + 1 + size) % size;
        int recv_chunk  = (rank - step + size) % size;

        int send_offset = send_chunk * base_chunk;
        int recv_offset = recv_chunk * base_chunk;
        int send_count  = (send_chunk == size - 1)
                          ? nelems - send_offset : base_chunk;
        int recv_count  = (recv_chunk == size - 1)
                          ? nelems - recv_offset : base_chunk;

        MPI_Sendrecv(data + send_offset, send_count, MPI_FLOAT, right, step,
                     data + recv_offset, recv_count, MPI_FLOAT, left,  step,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    free(recv_buf);
}

/* ---------- verification -------------------------------------------------- */

static int verify(float *ring_result, float *ref, int nelems, int rank)
{
    int errors = 0;
    for (int i = 0; i < nelems; i++) {
        if (fabsf(ring_result[i] - ref[i]) > MAX_ABS_ERR) {
            if (errors < 5)
                fprintf(stderr, "[rank %d] mismatch at i=%d: ring=%.4f ref=%.4f\n",
                        rank, i, ring_result[i], ref[i]);
            errors++;
        }
    }
    return errors;
}

/* ---------- bandwidth measurement ---------------------------------------- */

static double busbw_GBs(int nelems, int size, double time_s)
{
    /* bus bandwidth = algbw × 2(N-1)/N — counts each byte traversal */
    double algbw = (double)nelems * sizeof(float) / time_s / 1e9;
    return algbw * 2.0 * (size - 1.0) / size;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0) fprintf(stderr, "error: requires at least 2 processes\n");
        MPI_Finalize();
        return 1;
    }

    /* sizes chosen so nelems is always divisible by any typical P */
    static const int nelems_list[] = {
        1024, 4096, 16384, 65536, 262144, 1048576,
        4194304, 16777216, 67108864
    };
    const int nsizes = (int)(sizeof(nelems_list) / sizeof(nelems_list[0]));

    if (rank == 0)
        printf("nelems,bytes,ring_busbw_GBs,mpi_busbw_GBs,ring_vs_mpi_pct\n");

    int max_elems = nelems_list[nsizes - 1];
    float *ring_data = malloc(max_elems * sizeof(float));
    float *mpi_data  = malloc(max_elems * sizeof(float));
    float *ref       = malloc(max_elems * sizeof(float));

    for (int s = 0; s < nsizes; s++) {
        int nelems = nelems_list[s];
        int nbytes = nelems * (int)sizeof(float);

        /* initialise: rank i contributes value (i+1) to each element */
        for (int i = 0; i < nelems; i++) {
            ring_data[i] = (float)(rank + 1);
            mpi_data[i]  = (float)(rank + 1);
        }

        /* --- verify correctness once (first size) ------------------------ */
        if (s == 0) {
            float *ref_copy = malloc(nelems * sizeof(float));
            memcpy(ref_copy, mpi_data, nelems * sizeof(float));
            MPI_Allreduce(MPI_IN_PLACE, ref_copy, nelems, MPI_FLOAT, MPI_SUM,
                          MPI_COMM_WORLD);
            memcpy(ring_data, mpi_data, nelems * sizeof(float));
            ring_allreduce(ring_data, nelems, rank, size);
            int errors = verify(ring_data, ref_copy, nelems, rank);
            int total_errors;
            MPI_Reduce(&errors, &total_errors, 1, MPI_INT, MPI_SUM, 0,
                       MPI_COMM_WORLD);
            if (rank == 0) {
                if (total_errors == 0)
                    fprintf(stderr, "# verification PASSED (nelems=%d, P=%d)\n",
                            nelems, size);
                else
                    fprintf(stderr, "# verification FAILED: %d mismatches\n",
                            total_errors);
            }
            free(ref_copy);
        }

        /* --- benchmark ring AllReduce ------------------------------------ */
        for (int i = 0; i < nelems; i++) ring_data[i] = (float)(rank + 1);
        /* warmup */
        for (int w = 0; w < WARMUP_ITERS; w++) {
            memset(ring_data, 0, nelems * sizeof(float));
            for (int i = 0; i < nelems; i++) ring_data[i] = (float)(rank + 1);
            ring_allreduce(ring_data, nelems, rank, size);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int t = 0; t < TIMING_ITERS; t++) {
            for (int i = 0; i < nelems; i++) ring_data[i] = (float)(rank + 1);
            ring_allreduce(ring_data, nelems, rank, size);
        }
        double ring_time = (MPI_Wtime() - t0) / TIMING_ITERS;

        /* --- benchmark MPI_Allreduce ------------------------------------- */
        for (int w = 0; w < WARMUP_ITERS; w++) {
            for (int i = 0; i < nelems; i++) mpi_data[i] = (float)(rank + 1);
            MPI_Allreduce(MPI_IN_PLACE, mpi_data, nelems, MPI_FLOAT, MPI_SUM,
                          MPI_COMM_WORLD);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();
        for (int t = 0; t < TIMING_ITERS; t++) {
            for (int i = 0; i < nelems; i++) mpi_data[i] = (float)(rank + 1);
            MPI_Allreduce(MPI_IN_PLACE, mpi_data, nelems, MPI_FLOAT, MPI_SUM,
                          MPI_COMM_WORLD);
        }
        double mpi_time = (MPI_Wtime() - t1) / TIMING_ITERS;

        double ring_bw  = busbw_GBs(nelems, size, ring_time);
        double mpi_bw   = busbw_GBs(nelems, size, mpi_time);
        double ratio    = ring_bw / mpi_bw * 100.0;

        if (rank == 0)
            printf("%d,%d,%.3f,%.3f,%.1f\n",
                   nelems, nbytes, ring_bw, mpi_bw, ratio);
    }

    free(ring_data);
    free(mpi_data);
    free(ref);
    MPI_Finalize();
    return 0;
}
