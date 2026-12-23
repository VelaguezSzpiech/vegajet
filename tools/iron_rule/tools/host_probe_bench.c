/* Host CPU/DRAM probe for the Iron Rule hybrid offload model.
 * Offline, CPU-only: STREAM triad DDR4 bandwidth + AVX2 FMA FP32 and
 * AVX2 INT8 dot-product (vpmaddubsw/vpmaddwd) compute throughput.
 *
 * Build: gcc -O3 -march=native -fopenmp -o host_probe_bench host_probe_bench.c
 */
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_s(void) { return omp_get_wtime(); }

static void stream_triad(size_t n, int threads, double *out_gbs) {
    float *a = aligned_alloc(64, n * sizeof(float));
    float *b = aligned_alloc(64, n * sizeof(float));
    float *c = aligned_alloc(64, n * sizeof(float));
    if (!a || !b || !c) { fprintf(stderr, "oom\n"); exit(2); }
    const float q = 3.0f;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < n; i++) { a[i] = 1.0f; b[i] = 2.0f; c[i] = 0.0f; }
    /* Warm-up pass to fault pages and fill caches consistently. */
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < n; i++) c[i] = a[i] + q * b[i];
    double best = 1e30;
    const int reps = 12;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (size_t i = 0; i < n; i++) c[i] = a[i] + q * b[i];
        double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    volatile float sink = c[0] + c[n - 1];
    (void)sink;
    double bytes = 3.0 * (double)n * sizeof(float); /* 2 reads + 1 write */
    *out_gbs = bytes / best / 1e9;
    free(a); free(b); free(c);
}

static void avx2_fp32_fma(int threads, double *out_gflops) {
    const long iters = 20000000L;
    const int reps = 3;
    double best = 1e30;
    volatile float sink = 0.0f;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        #pragma omp parallel num_threads(threads)
        {
            __m256 a0 = _mm256_set1_ps(1.0001f), a1 = _mm256_set1_ps(1.0002f);
            __m256 a2 = _mm256_set1_ps(1.0003f), a3 = _mm256_set1_ps(1.0004f);
            __m256 a4 = _mm256_set1_ps(1.0005f), a5 = _mm256_set1_ps(1.0006f);
            __m256 a6 = _mm256_set1_ps(1.0007f), a7 = _mm256_set1_ps(1.0008f);
            __m256 b = _mm256_set1_ps(0.999999f), c = _mm256_set1_ps(1e-7f);
            for (long i = 0; i < iters; i++) {
                a0 = _mm256_fmadd_ps(a0, b, c); a1 = _mm256_fmadd_ps(a1, b, c);
                a2 = _mm256_fmadd_ps(a2, b, c); a3 = _mm256_fmadd_ps(a3, b, c);
                a4 = _mm256_fmadd_ps(a4, b, c); a5 = _mm256_fmadd_ps(a5, b, c);
                a6 = _mm256_fmadd_ps(a6, b, c); a7 = _mm256_fmadd_ps(a7, b, c);
            }
            __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            s = _mm256_add_ps(s, _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
            float tmp[8];
            _mm256_storeu_ps(tmp, s);
            #pragma omp atomic
            sink += tmp[0];
        }
        double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    (void)sink;
    /* 8 independent 8-wide FMA x 2 flops = 128 flops per iteration per thread. */
    *out_gflops = (double)iters * 128.0 * (double)threads / best / 1e9;
}

static void avx2_int8_dot(int threads, double *out_gops) {
    /* vpmaddubsw (32 u8*s8 products -> 16 s16) + vpmaddwd (16 s16*s16 ->
     * 8 s32) is the AVX2 quantized GEMV inner loop used by VJ_Q4/Q8 kernels.
     * 4 maddubs + 4 madd x 32 MACs per loop = 256 MACs = 512 ops per iter/thread. */
    const long iters = 20000000L;
    const int reps = 3;
    double best = 1e30;
    volatile double sink_sum = 0.0;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        #pragma omp parallel num_threads(threads)
        {
            __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
            __m256i a0 = _mm256_set1_epi8(3), b0 = _mm256_set1_epi8(7);
            __m256i a1 = _mm256_set1_epi8(5), b1 = _mm256_set1_epi8(11);
            __m256i one = _mm256_set1_epi16(1), two = _mm256_set1_epi16(2), three = _mm256_set1_epi16(3);
            for (long i = 0; i < iters; i++) {
                __m256i p0 = _mm256_maddubs_epi16(a0, b0);
                __m256i p1 = _mm256_maddubs_epi16(a1, b1);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, one));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, one));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p0, two));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p1, three));
            }
            __m256i s = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
            int32_t tmp[8];
            _mm256_storeu_si256((__m256i *)tmp, s);
            #pragma omp atomic
            sink_sum += (double)tmp[0];
        }
        double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    (void)sink_sum;
    double ops = (double)iters * 512.0 * (double)threads;
    *out_gops = ops / best / 1e9;
}

int main(void) {
    size_t n = (size_t)(192u * 1024u * 1024u / sizeof(float)); /* 192 MiB/array -> 576 MiB triad */
    double gbs1 = 0, gbs24 = 0, gbs12 = 0;
    stream_triad(n, 1, &gbs1);
    stream_triad(n, 12, &gbs12);
    stream_triad(n, 24, &gbs24);
    double fp1 = 0, fp24 = 0, int1 = 0, int24 = 0;
    avx2_fp32_fma(1, &fp1);
    avx2_fp32_fma(24, &fp24);
    avx2_int8_dot(1, &int1);
    avx2_int8_dot(24, &int24);
    printf("{\n");
    printf("  \"cpu_threads\": 24,\n");
    printf("  \"stream_triad_bytes_per_array\": %zu,\n", n * sizeof(float));
    printf("  \"stream_triad_1t_gbs\": %.3f,\n", gbs1);
    printf("  \"stream_triad_12t_gbs\": %.3f,\n", gbs12);
    printf("  \"stream_triad_24t_gbs\": %.3f,\n", gbs24);
    printf("  \"avx2_fp32_fma_1t_gflops\": %.3f,\n", fp1);
    printf("  \"avx2_fp32_fma_24t_gflops\": %.3f,\n", fp24);
    printf("  \"avx2_int8_dot_1t_gops\": %.3f,\n", int1);
    printf("  \"avx2_int8_dot_24t_gops\": %.3f\n", int24);
    printf("}\n");
    return 0;
}
