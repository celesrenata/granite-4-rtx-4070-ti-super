# P5.0 window B: prefill profile (scope 4) and memory contract (scope 5)

Host gremlin-1, NixOS generation 810 (not 801, as in window A), RTX 4070 Ti SUPER, 16,376 MiB, power limit 295 W. Window 2026-11-28 23:40 to 00:25 UTC.
Granite was stopped for the window and restarted at the end. `host-state-before-b.json` was written after the stop (the prior running state is in `.agents/tasks/p5-0/state.md`); `host-state-after-b.json` is the restored state.
Engine under test: instrumented staging build 0effbe5 in `/root/p5-0-stage/build-instr` (same as window A). Nothing under /etc/nixos was touched and no profile was activated.

## 1. Measured dense tensor-core peaks (`analysis/peak.json`, `peak/`, source `scripts/p5_0_mma_peak.cu`)
Register-only `mma.sync` loops, 66 blocks x 512 threads, 8 independent accumulators, about 3 s per rep, 4 reps in each of 5 processes (20 reps per type).
SASS check with cuobjdump: only `HMMA.16816.F32.BF16` and `QMMA.16832.F32.E4M3.E4M3`. The 200 ms sampler (`peak/gpu-peak.csv.gz`) shows SM clock median 2,835 MHz (min 2,640), power median 226 W (max 237.5 W, limit 295 W), 64 C max, so no power cap was hit.

| type (FP32 accumulate) | flop/clk/SM | TFLOP/s median (min..max, 20 reps) | spread |
| --- | ---: | ---: | ---: |
| BF16 m16n8k16 | 1024 | **190.96** (190.64..191.60) | 0.5% |
| FP8 e4m3 m16n8k32 | 2048 | **381.91** (381.84..383.13) | 0.34% |

Resolution of 88 vs 176: 1024 flop/clk/SM x 66 SMs x 2.61 GHz (spec boost) = 176.4 TFLOP/s, so the review's 176 is the per-clock peak at spec boost. This card sustained about 2.83 GHz in the loop, which gives the measured 191 TFLOP/s. The BF16 rate with FP32 accumulate is the full 1024 flop/clk/SM. The 88 figure would need 512 flop/clk/SM, and the loop did not show that. ncu agrees: the production GEMM at 101 TFLOP/s shows tensor pipe active 57.3% at 2.61 GHz, so 100% is about 176 TFLOP/s at that clock. FP8 is exactly 2.0x BF16.
Not tested: FP16 inputs, FP16 accumulate, wgmma (not on SM89). The loop uses fixed operands; real data can draw more power and lower the clock.

## 2. Prefill profile at 32K (`analysis/prefill_breakdown.json`, `analysis/ncu_summary.json`, `analysis/headroom.json`)
Cold prompt of 29,651 random token ids (58 chunks of 512 rows, the last 467), production shape (sessions 1, pool 147456, EAGLE k4), `max_tokens` 8. The timeline is from nsys 2026.5.2 `--trace=cuda` (request 2 of one run). The engine's trace line for that request says target_prefill 10,036.9 ms and catch-up 296.7 ms. An untraced run gave 9,988 to 10,020 ms and 295 to 296 ms, so nsys added no measurable time.
Per-kernel counters are from ncu 2025.2.1 (the binary prints 2025.2.1.0, build 35987062) on two single layers: chunk 28 (M=512, c0=14,336) and chunk 57 (M=467, c0=29,184, the deepest context). ncu 2026.4 was not tried. ncu flushes L2 before each kernel (default cache control) and clocks were left free (`--clock-control none`). The nsys timeline has no flush and is the source of the table below.

| family (per 32K prefill, 40 layers x 58 chunks) | time ms | share | nominal TFLOP | TFLOP/s | % of BF16 peak 190.96 | % of FP8 peak 381.91 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attention (`prefill_attention_q_kernel`, int KV) | 4,768.6 | 47.6% | 288.1 | 60.4 | 31.6 | 15.8 |
| GEMM gate+up (kF32 output) | 2,493.9 | 24.9% | 248.7 | 99.7 | 52.2 | 26.1 |
| GEMM down (kResidual) | 1,296.1 | 12.9% | 124.4 | 96.0 | 50.2 | 25.1 |
| GEMM qkv (kBf16) | 624.6 | 6.2% | 59.7 | 95.6 | 50.0 | 25.0 |
| GEMM o_proj (kResidual) | 445.9 | 4.4% | 39.8 | 89.2 | 46.7 | 23.4 |
| silu*up (reads FP32 gu, writes bf16) | 231.6 | 2.3% | | | | |
| rmsnorm (2 per layer) | 89.5 | 0.9% | | | | |
| rope split + KV append | 51.4 | 0.5% | | | | |
| embed, lm head | 20.6 | 0.2% | | | | |
| **target total** | **10,022.3** | 100% | | | | |
| all four GEMMs | 4,860.5 | 48.5% | 472.6 | 97.2 | 50.9 | 25.4 |
| drafter (EAGLE) catch-up, interleaved every 4 chunks | 296.7 | | | | | |

Drafter catch-up: 145.3 ms GEMM, 117.2 ms attention, 20.0 ms concat, 5.8 ms silu, the rest small (`drafter_catchup.by_family`).
Coverage: summed target kernel time is 10,022.3 ms against the engine's 10,036.9 ms (99.85%, 14.6 ms unaccounted). Catch-up kernels sum to 296.7 ms against the engine's 296.7 ms. The first-to-last span of the target region, including the interleaved drafter groups, is 10,292 ms.
The GEMM kernels are `gemm_fp8w_kernel`: weights are stored FP8 and dequantized in the kernel to BF16 operands for `HMMA.16816.F32.BF16`. Production uses no FP8 mma today.

ncu, one layer each (`analysis/ncu_summary.json`, SM clock 2.60 to 2.70 GHz in the GEMMs):
- GEMM tensor pipe active 50 to 57% (gate+up 57.3%, qkv 54.4%, down 54.7%, o_proj 50.2%), ALU pipe about 31 to 33%, FMA pipe about 10 to 11%.
- GEMM TFLOP/s at chunk 28: qkv 97.8, o_proj 91.2, gate+up 101.0, down 97.2. At chunk 57 (467 rows on 512-row tiles): 90.2, 85.5, 92.9, 89.7.
- Attention: 2.04 ms and 59.9 TFLOP/s at chunk 28, 3.96 ms and 56.9 TFLOP/s at chunk 57, tensor pipe 32.3% and 30.5%. Its FLOPs are nominal causal counts and its mma type is not the BF16 one, so its percentages are indicative only.
- `silu*up` averages 99.8 us per chunk. Its DRAM throughput was not extracted into the summary (see the raw CSVs).

Headroom for native FP8 prefill (`analysis/headroom.json`, arithmetic only; no FP8 kernel exists or was run): the GEMMs run at 50.9% of the measured BF16 peak (about 55% of the peak at their own clock). Their 472.6 TFLOP take 4.86 s today, 2.48 s at 100% of BF16 peak and 1.24 s at 100% of FP8 peak. An FP8 kernel at today's efficiency would take about 2.43 s, which would bring the 10.0 s prefill to about 7.6 s (1.32x). Attention (47.6% of the time) does not change. Activation quantisation cost and accuracy are not included. Raising the BF16 GEMMs alone to 80% of the benchmark peak would give about 8.3 s.

## 3. Memory contract (`analysis/memory.json`, `memory/`, `failclosed/`)
`G4_MEM_LOG=1` (cudaMemGetInfo) stage marks plus a 200 ms nvidia-smi sampler. Reserve = 16,376 MiB minus the nvidia-smi `memory.used` maximum over the launch. The rule is 512 MiB.

| launch | shape and workload | peak MiB | reserve MiB | 512 MiB rule |
| --- | --- | ---: | ---: | --- |
| M1 | production: sessions 1, pool 147,456, max-context 147,456, EAGLE; 32K+128, then cached-25K (2-token replies) | 15,891 | 485 | below |
| M4 | same shape, heavier workload: B5 ctx cells up to 32K+256, same-doc questions, cached-25K reply sweep up to 256 tokens | 15,959 | 417 | below |
| M2 | reader profile (tested only): sessions 3, pool 114,688, max-context 65,536, EAGLE; 32K+128, cached-25K, 3 concurrent 32K | 14,421 | 1,955 | meets |
| M3 | same reader profile, EAGLE off | 13,789 | 2,587 | meets |

Stage marks, production shape (M1, MiB used): context 217, weights 8,211, KV arena 15,051 (+6,840), session 0 15,217 (+166), EAGLE head and draft KV 15,725 (+508), warm-up 15,729, after the first request 15,867 (+138, the lazily allocated prefill scratch), maximum 15,891.
Reader profile with EAGLE (M2): arena 13,531 (+5,320), sessions +112/+14/+14, EAGLE +472, warm-up 14,159, maximum 14,421. Without EAGLE (M3): 13,683 after warm-up, 13,789 maximum.
M1 and M4 differ only in workload, so the reserve depends on the workload. M4 (417 MiB) matches window A's 15,959 and is the lower figure observed. Nothing was deployed.
The M1 and M2 samplers kept running after the engine stopped (a `pkill` in the launch wrapper ended the wrapper shell), so `scripts/p5_0_mem_summary.py` cuts their whole-launch peaks to the engine's lifetime. The per-step peaks use the client request windows.

Fail-closed readiness (`failclosed/`, engine run directly on stdin, no EAGLE except the last row, a 3,000-token request, 8 tokens, same prompt in every run):

| run | `--kv-pool-tokens` | G4_REQUIRE_PREFILL_SCRATCH | exit code | observed |
| --- | ---: | --- | ---: | --- |
| require-pool158000-fits | 158,000 | 1 | 0 | starts, scratch fits, reply `[291,198,198,74694,198,198,334,16533]` |
| unset-pool162000 | 162,000 | unset | 0 | starts and prints `WARNING: prefill scratch (97 MiB) does not fit (94 MiB free) ... very slow`. The warning appears at the first long request, not at startup. The request took 52 s against 6 to 7 s when the scratch fits. The reply `[291,13,198,198,74694,198,198,334]` differs from the batched path's reply at the second token (cause not isolated). |
| require-pool162000 | 162,000 | 1 | 1 | refuses to start: `prefill scratch does not fit (needs about 97 MiB, 98 MiB free); G4_REQUIRE_PREFILL_SCRATCH=1 refuses the slow per-position fallback. Lower --kv-pool-tokens / --max-context / --sessions.` Nothing was served. |
| unset-prod-eagle, require-prod-eagle | 147,456 (production, EAGLE on) | unset, 1 | 0, 0 | both start and give the same reply. With the flag the scratch is allocated in the startup check (+102 MiB at warm-up instead of +98 MiB at the first request). |

Pools of 165,000 and above failed earlier, at the KV arena allocation. Default behaviour (flag unset) is unchanged: it starts and falls back with the WARNING. The flag was not set in any API launch.

## Not measured or unproven
- ncu 2026.4 was not run. The ncu layers are chunks 28 and 57 only. A first attempt landed near chunks 26 and 55 (skip count drift); it was discarded and its reports were not kept.
- FP8 prefill performance is arithmetic only. FP16 and FP16-accumulate peaks were not measured.
- Power during the real prefill was not sampled (the nsys and ncu runs had no sampler).
- The 801 generation baselines are not reproducible; the window ran on 810.
- The cause of the different reply under the per-position fallback was not isolated.

## Files
- `analysis/{peak,prefill_breakdown,ncu_summary,headroom,memory}.json`.
- `peak/` (runs.jsonl, gpu-peak.csv.gz, nvidia-smi-q.txt), `prof/` (gzipped nsys cuda_gpu_trace CSV, engine stderr and stdout of the nsys and plain runs), `ncu/` (raw and details CSV exports of the two layers, report sha256, version).
- `memory/` (engine stderr, 200 ms CSVs, client records, launch configs), `failclosed/`, `logs/` (host-side scripts fc.sh, prof.sh, ncu.sh, runm.sh, runm4.sh).
- Scripts: `scripts/p5_0_mma_peak.cu`, `p5_0_prefill_breakdown.py`, `p5_0_ncu_summary.py`, `p5_0_mem_summary.py`.
- The `.ncu-rep` and `.nsys-rep` binaries stay on the host in `/root/p5-0-stage/winb/` and are not committed.
