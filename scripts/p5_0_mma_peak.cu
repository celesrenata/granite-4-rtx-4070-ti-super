// P5.0 dense tensor-core peak on SM89 (RTX 4070 Ti SUPER): register-only mma.sync loops, no memory traffic.
//   BF16 m16n8k16, FP32 accumulate   (2*16*8*16 = 4096 flop per mma)
//   FP8 e4m3 m16n8k32, FP32 accumulate (2*16*8*32 = 8192 flop per mma)
// Based on scripts/mma_peak_b12.cu in the Bonsai repo. Build on the host:
//   nvcc -O3 -arch=sm_89 -o p5_0_mma_peak p5_0_mma_peak.cu
// Run: ./p5_0_mma_peak [reps] [seconds_per_rep]
// Each rep: one launch of `blocks = SM count` blocks of 512 threads, timed with CUDA events and, inside the kernel, with clock64.
// flop/clk/SM comes from clock64 (independent of the clock the GPU settled at); TFLOP/s (event) is what the card sustains under
// this load including clock and power limits. The iteration count is calibrated so each rep lasts about seconds_per_rep, so the
// card reaches its sustained clock. Prints one JSON object per instruction type per rep (JSON lines), then a summary line.
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)
#define NACC 8

template <int KIND>
__global__ void mma_loop(int iters, int *sink, long long *cycles) {
    float c[NACC][4];
    for (int j = 0; j < NACC; j++) for (int k = 0; k < 4; k++) c[j][k] = 0.f;
    unsigned a0 = threadIdx.x * 0x01010101u, a1 = a0 + 0x01000100u, a2 = a0 ^ 0x3c3c3c3cu, a3 = a0 + 7u, b0 = a0 ^ 5u, b1 = a0 ^ 9u;
    __syncthreads();
    long long t0 = clock64();
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int j = 0; j < NACC; j++) {
            if (KIND == 0) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
    __syncthreads();
    long long t1 = clock64();
    float acc = 0;
    for (int j = 0; j < NACC; j++) for (int k = 0; k < 4; k++) acc += c[j][k];
    if (acc == 1.2345f) sink[0] = (int)acc;  // keeps the accumulators alive
    if (threadIdx.x == 0) cycles[blockIdx.x] = t1 - t0;
}

template <int KIND>
static int run(const char *name, double flop_per_mma, int sms, int reps, double secs, int *sink, long long *cyc, const char *mma_text, const cudaDeviceProp &prop) {
    const int threads = 512, warps = threads / 32;
    long long *hc = (long long *)malloc(sizeof(long long) * sms);
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    // warm-up and calibration: time a short launch, scale iterations to secs
    int iters = 2000;
    for (int w = 0; w < 3; w++) { mma_loop<KIND><<<sms, threads>>>(iters, sink, cyc); }
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(t0));
    mma_loop<KIND><<<sms, threads>>>(iters, sink, cyc);
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    iters = (int)(iters * (secs * 1000.0 / ms));
    std::vector<double> tflops, perclk;
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(t0));
        mma_loop<KIND><<<sms, threads>>>(iters, sink, cyc);
        CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
        CK(cudaEventElapsedTime(&ms, t0, t1));
        CK(cudaMemcpy(hc, cyc, sizeof(long long) * sms, cudaMemcpyDeviceToHost));
        long long maxc = 0;
        for (int b = 0; b < sms; b++) if (hc[b] > maxc) maxc = hc[b];
        double flop_block = (double)warps * iters * NACC * flop_per_mma;
        double tf = flop_block * sms / (ms * 1e-3) / 1e12;
        double pc = flop_block / (double)maxc;
        double eff_mhz = (double)maxc / (ms * 1e-3) / 1e6;
        tflops.push_back(tf);
        perclk.push_back(pc);
        printf("{\"kind\": \"%s\", \"mma\": \"%s\", \"rep\": %d, \"iters\": %d, \"ms\": %.2f, \"flop_per_clk_per_sm\": %.1f, \"tflops_event\": %.2f, \"effective_sm_mhz_from_clock64\": %.0f}\n",
               name, mma_text, r, iters, ms, pc, tf, eff_mhz);
        fflush(stdout);
    }
    std::vector<double> s = tflops;
    std::sort(s.begin(), s.end());
    printf("{\"kind\": \"%s\", \"summary\": true, \"device\": \"%s\", \"sm_count\": %d, \"reps\": %d, \"tflops_min\": %.2f, \"tflops_median\": %.2f, \"tflops_max\": %.2f, \"flop_per_clk_per_sm_max\": %.1f}\n",
           name, prop.name, sms, reps, s.front(), s[s.size() / 2], s.back(), *std::max_element(perclk.begin(), perclk.end()));
    fflush(stdout);
    free(hc);
    return 0;
}

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 5;
    double secs = argc > 2 ? atof(argv[2]) : 2.0;
    int dev = 0, sms = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    int *sink = nullptr;
    long long *cyc = nullptr;
    CK(cudaMalloc(&sink, sizeof(int)));
    CK(cudaMalloc(&cyc, sizeof(long long) * sms));
    if (run<0>("bf16_f32acc", 4096.0, sms, reps, secs, sink, cyc, "m16n8k16 bf16 bf16 f32", prop)) return 1;
    if (run<1>("fp8_e4m3_f32acc", 8192.0, sms, reps, secs, sink, cyc, "m16n8k32 e4m3 e4m3 f32", prop)) return 1;
    return 0;
}
