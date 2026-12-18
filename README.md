# Granite 4.2 8B on one RTX 4070 Ti Super

A single-purpose inference engine for Granite 4.2 8B on one NVIDIA RTX 4070 Ti
Super (16 GB, sm_89), written in C++20 / CUDA with a dependency-light Python
API in front (stdlib only plus `regex` for the tokenizer). It is not a
general engine: the constants, memory plan and kernels are written for this
one model on this one GPU.

**Status: P6 shipped to production; RAM parking implemented (prepared, not
applied).** The CUDA engine loads FP8 weights, runs the full Granite 4.2 8B
forward pass, and serves deterministic GPU generation through the native
inference binary. A prompt is one tensor-core prefill call, greedy decode is
a CUDA graph chained on the device (no host round trip per token), and the
EAGLE draft head (trained, tree drafting, adaptive policy) verifies drafted
tokens in batched forwards. On an RTX 4070 Ti Super, steady batch-1 decode
is about **13.95 ms/token (~72 tps)** at short context and 14.5 ms/token at
2 K context (the weight-streaming roofline is 13.3 ms); a 500-token prompt
prefills in ~122 ms. See [`docs/phases.md`](docs/phases.md) for commands and
conditions. The stdlib Python HTTP layer serves OpenAI-style chat
completions (tools, streaming, evidence post-filter) through a resident
engine process, gated by a GPU parity check against the fp32 transformers
reference; gremlin-1 runs it as a NixOS service (~0.23 s for a short
answer). Phase record: P0 scaffold → P1 weights → P2 kernels → P3
integration → P4 performance/EAGLE → P5.0/P5.1 memory, scheduler and
prefill qualification → P6 reader-shape activation (generation 811) → RAM
parking (host-RAM KV tier, [`docs/ram-parking.md`](docs/ram-parking.md)).

`reference/qwen3-27b-5090/` is a different model/GPU kept for layout
conventions only. No kernels, code or numbers were copied from it.

## Model spec (planning constants)

| Constant | Value |
| --- | ---: |
| Layers | 40 |
| Hidden size | 4096 |
| Intermediate (MLP) size | 12800 |
| Attention heads / KV heads | 32 / 8 (GQA, ratio 4) |
| Head dim | 128 |
| Vocab size | 100352 |
| Max context | 131072 |

Source of truth: [`frontend/config.py`](frontend/config.py) and
[`engine/src/model_config.h`](engine/src/model_config.h), cross-checked by
tests. The weight-loading phase (P1) re-validates these against the
checkpoint's `config.json` and rejects it on any mismatch.

## API

| Endpoint | Response |
| --- | --- |
| `GET /health` | 200 — `{"status":"ok","inference":"available"\|"unavailable",...}`; **503** when the engine is unhealthy (fail-closed watchdog); adds a `kv_parking` block when parking is on |
| `GET /metrics` | 200 — model constants, served context window, GPU target, engine status; `queue` block when parking is on |
| `GET /v1/models` | 200 — model card list; `"status"` follows the parity gate |
| `GET /v1/models/<id>` | 200 card, or 404 `model_not_found` |
| `POST /v1/chat/completions` | 200 completion (or SSE stream with `"stream": true`) when a passing parity-gate artifact is loaded; 400 for invalid requests; **501** `inference_unavailable` without a gate; **503** `engine_unavailable` / `engine_failed` when the engine cannot serve (fail-closed); **504** `generation_timeout` (600 s per request) |
| `POST /v1/chat/completions` (RAM parking on) | additionally **503** `queue_timeout` (waited longer than `GRANITE4_QUEUE_TIMEOUT_S`, default 900 s) and **503** `queue_full` (more than `GRANITE4_QUEUE_MAX`, default 32, waiting), both with `Retry-After: 30`; see [docs/ram-parking.md](docs/ram-parking.md) |

Serving is gate-driven: `scripts/parity_gate.py` writes an artifact on PASS
and `granite4-api --gate-artifact <path>` serves only with it. A GPU gate
(`--gpu`) makes the API keep one `granite4-infer serve --gpu 1` process
resident. The NixOS module wires all of this up (see
[docs/deployment.md](docs/deployment.md)).

```sh
python3 -m frontend.api --port 8080 --gate-artifact .gt/parity_gate.json
curl -s -X POST localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"granite-4.2-8b","messages":[{"role":"user","content":"hi"}]}'
```

## Build

```sh
# Host-only (works without the CUDA toolkit; used by the Nix checks and the Python tests):
cmake -S . -B build -G Ninja -DGRANITE_ENABLE_CUDA=OFF
cmake --build build
ctest --test-dir build --output-on-failure

# Full build (requires nvcc; CUDA objects target sm_89 explicitly):
cmake -S . -B build -G Ninja
cmake --build build
```

CUDA objects target sm_89 only. Three device tests (`granite4-kernel-test`,
`granite4-verify-gemv-test`, `granite4-kv-park-device-test`) need a live GPU
and are re-run on the GPU host. The Nix build's ctest exclude list predates
the third (`flake.nix` excludes only `kernels_device|verify_gemv_device`), so
`nix build .#engine-cuda` currently needs that exclusion extended.

## Tests

```sh
uv run --group dev pytest        # or: python3 -m pytest if pytest is installed
```

All tests run without a GPU or CUDA toolkit (23 test modules, 286 tests; the
GPU-gated drafter tests self-skip). Highlights:

- [`tests/test_api.py`](tests/test_api.py) — live HTTP checks of all endpoints,
  including the full 400-validation matrix and the 501 boundary.
- [`tests/test_config.py`](tests/test_config.py) — Python model constants, config
  validation, and a cross-check that the C++ header holds the same values and
  that CMake targets arch 89.
- [`tests/test_serving.py`](tests/test_serving.py) /
  [`tests/test_fail_closed.py`](tests/test_fail_closed.py) — gate-driven
  availability, the 501-vs-503 state machine and the watchdog/exit-code-3
  behaviour.
- [`tests/test_queue_control.py`](tests/test_queue_control.py) /
  [`tests/test_ram_parking_full.py`](tests/test_ram_parking_full.py) — queue
  limits, cancellation and the full-size 131,072-position parking contract.
- [`engine/tests/`](engine/tests/) — 19 ctest suites for the engine: 16 run
  on the host-only build, 3 are GPU-gated device tests.

## Docs

- [docs/architecture.md](docs/architecture.md) — components, request flow, status model, ABI
- [docs/phases.md](docs/phases.md) — P0→P5.1 plan with exit criteria and measured results
- [docs/memory.md](docs/memory.md) — weight/KV budget math for the 16 GB card
- [docs/deployment.md](docs/deployment.md) — NixOS service, release pins, smoke checks
- [docs/ram-parking.md](docs/ram-parking.md) — host-RAM KV parking tier
- [docs/p6.md](docs/p6.md) — P6 activation summary and decisions
- [docs/p5-1.md](docs/p5-1.md), [docs/p5-0.md](docs/p5-0.md) — phase reports and protocols
- [docs/journey.md](docs/journey.md) — the full engineering narrative

## Limitations

- Concurrency equals `sessions`: up to N requests run at once and decode
  batched (plain and EAGLE), further requests queue. Conversations stay
  resident (`serve --sessions N`, NixOS `sessions`), each with its own EAGLE
  state, on one shared paged KV pool plus
  one draft-KV pool (`--kv-pool-tokens`, default N x `maxContext`). A request
  resumes the session sharing the longest prefix with its prompt, so
  interleaved chats skip re-prefilling their history. A pool smaller than
  N x `maxContext` is oversubscribed: idle sessions' caches are evicted LRU
  and a request waits while running requests hold the pages it needs.
  gremlin-1 runs 2 x 65536 slots on a 131072-position K5:V4 pool with the
  EAGLE r15long head at k4 (see docs/deployment.md and docs/ram-parking.md
  for the current live shape and the prepared parking tier).
- Greedy only on the GPU serving path; seeded top-p exists in the CLI.
- `maxContext` (default 8192) bounds prompt + completion per request.
- Weights are FP8 e4m3 with per-tensor scales; outputs agree with the fp32
  reference within bf16 rounding, not bit for bit (see docs/phases.md).
