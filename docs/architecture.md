# Architecture

Single-purpose engine: **Granite 4.2 8B → one RTX 4070 Ti Super
(sm_89)**. One model, one GPU, one shared library, one native inference
binary, one small Python server. There is deliberately no general-purpose
layer. (Sections on the Phase-0 scaffold are kept where still true; the
serving, KV-pool and speculative-decode layers landed in P3–P6.)

## Components

```
                +--------------------------------------------+
                | frontend/  (Python stdlib + regex only)   |
                |  api.py            HTTP server + validation|
                |  engine_service.py resident engine process |
                |                    queue control, parking  |
                |  config.py         model constants (P-side) |
                |  chat_template.py  Granite chat template   |
                |  tokenizer.py      byte-level BPE          |
                |  tool_calls.py     streaming tool parser   |
                |  evidence_filter.py opt-in post-filter     |
                |  engine_bridge.py  optional ctypes probe   |
                +-------------------+------------------------+
                                    | stdin/stdout line protocol
                +-------------------v------------------------+
                | engine/  (C++20 / CUDA)                    |
                |  granite4-infer    forward|generate|serve  |
                |  forward_gpu.*     prefill + decode graphs |
                |  kv_pool.*         paged KV + prefix cache |
                |  kv_park.*         host-RAM parking tier   |
                |  prefill_sched.h   chunked prefill budget  |
                |  eagle_gpu.*       EAGLE draft head        |
                |  model_config.h    constants (C++ side)    |
                |  capi.cc           C ABI: metadata + status|
                +--------------------------------------------+
```

- **frontend/** — `http.server.ThreadingHTTPServer`, `json`, `time`,
  `ctypes`, plus `regex` for the tokenizer. The request lifecycle is
  validate → reject (4xx) → queue/admit → resident engine → reply. The
  engine subprocess (`granite4-infer serve --gpu 1`) is kept resident and
  multiplexed by request id over its stdin/stdout line protocol; one process
  serves all concurrent requests.
- **engine/** — one shared library plus two binaries (`granite4-infer`,
  `granite4-checkpoint`) and a flat C ABI
  ([`engine/src/capi.h`](../engine/src/capi.h)) that exposes only model
  metadata, status and safetensors validation. All inference goes through
  the `granite4-infer` subprocess protocol, not the ABI. The host side
  compiles with any C++20 compiler; CUDA objects are added only when
  `GRANITE_ENABLE_CUDA=ON`, always for arch 89 (`CMAKE_CUDA_ARCHITECTURES
  89`, no `native`, no auto-detect).

## Request flow (POST /v1/chat/completions)

1. Parse body as JSON; must be an object.
2. `model` must equal `granite-4.2-8b`; anything else → 400 `unknown_model`.
3. `messages` must be a non-empty array; `role ∈ {system, user, assistant,
   tool}`; content may be a string or a list of parts (text parts joined).
   Type errors → 400 with the offending index.
4. Optional fields validated: `max_tokens` (positive int),
   `temperature ∈ [0, 2]`, `tools` (list of tool definitions), `stream`,
   `tool_choice`. Malformed shapes → 400 (`invalid_tools`,
   `invalid_max_tokens`, ...).
5. No passing parity-gate artifact loaded → **501**
   `inference_unavailable`. With a gate: the request is rendered through the
   chat template, tokenized, and admitted to the resident engine. With RAM
   parking on, admission is queued (`{"id":N,"admitted":true}` acks;
   503 `queue_timeout` / `queue_full` with `Retry-After: 30` on limit hits).
6. The engine resumes the session sharing the longest prompt prefix (skipping
   re-prefill), runs prefill + decode (EAGLE draft head when configured),
   and streams the generated ids back; the frontend detokenizes, parses tool
   calls, optionally applies the evidence post-filter, and replies (JSON or
   SSE stream).

Other non-400 outcomes: 503 `engine_unavailable` / `engine_failed`
(fail-closed: a failed engine start makes `/health` 503 and the watchdog
exits with code 3 so systemd restarts the unit), 504
`generation_timeout` (600 s per request), 499 (client disconnected with
`GRANITE_ENGINE_CANCEL=1`; nothing is sent). All other routes → 404 with
the same error shape. Error bodies are always
`{"error": {"message", "type", "code"}}`.

## Serve process and KV pool

- The engine `serve` subcommand owns the device: weights, the paged KV pool
  (`engine/src/kv_pool.{h,cc}` — 64-position pages, chained-hash prefix
  cache with token verification, LRU eviction of unreferenced cached pages),
  the concurrent scheduler, and per-session state. Sessions
  (`--sessions N`, max 16) each keep their conversation resident with its
  own EAGLE fork; a request attaches to the session with the longest
  matching prefix.
- The shared KV pool is `--kv-pool-tokens` positions (default
  sessions × max-context). An undersized pool is oversubscribed: idle
  sessions are evicted LRU, or with RAM parking (`--kv-park-mib`,
  `engine/src/kv_park.{h,cc}`) their tail pages are copied to pinned host
  RAM and restored on resume; `--queue-control` makes the engine ack/admit
  requests and honour `{"cancel": id}` lines.
- Optional: chunked prefill (`G4_PREFILL_BUDGET`, default off) bounds the
  prefill chunk so concurrent sessions see short decode stalls.

## Wire protocol (frontend ↔ granite4-infer)

stdin/stdout, one JSON object per line each way:

- request: `{"tokens": [...], "max_tokens": N, "seed": S, "draft_lookup": K,
  "eos": ID, "eagle": K, "id": N}` (plus `{"cancel": id}` lines);
- engine stdout: `{"ready": ...}` once, then one generate document per
  request id, plus (parking on) `{"engine_stats": {...}}` lines the frontend
  filters, and admission acks `{"id": N, "admitted": true}` with
  queue control on.

## Status model

The C ABI keeps its Phase-0 vocabulary (still accurate for what it reports):

| Value | Meaning |
| --- | --- |
| `ok` | server reachable, API responsive |
| `unimplemented` | library loaded, no inference through the ABI (always — inference is the subprocess, not the library) |
| `no-device` | library loaded, no usable CUDA device / wrong arch |
| `unavailable` | library missing or ABI drift (for `/metrics.engine`; the API itself stays up) |

At the API level availability is gate-driven: `/health` reports
`inference: available` only after a passing parity-gate artifact is loaded,
returns 503 when the engine is unhealthy, and exposes a `kv_parking` block
when parking is on. `/v1/models` and `/metrics` report the *served* context
window (`GRANITE4_MAX_CONTEXT`) alongside the native 131,072.

Honesty rule (unchanged since P0): no endpoint reports inference-ready or
returns sampled tokens until the GPU parity gate passes on this build.

## C ABI (metadata surface)

- `granite4_get_model_info(out)` — copies the target model constants and the
  `sm_89` target. Spec values, not loaded state.
- `granite4_status(out)` — status code, device-present flag, text. Always
  `unimplemented` (the ABI never carried inference). Device probing is
  compiled in only for CUDA builds; host-only builds report
  `cuda_device_present = 0`.
- `granite4_validate_safetensors(path, out)` — header-only safetensors
  validation with a diagnostic string.

No allocation, no locking, NULL-tolerant.

## Threading and lifetime

- Frontend: `ThreadingHTTPServer`; per-request state lives in
  `EngineService` (one resident engine subprocess, request-id waiter table,
  queue-control bookkeeping, `_abandoned` ids for late replies after
  cancels/timeouts). A watchdog thread supervises the engine and exits the
  process with code 3 when a started engine dies (systemd restarts it).
- Engine: the `serve` loop owns the device behind one thread; the stdin
  reader thread feeds request lines; session/park bookkeeping is
  single-threaded within the loop.

## File map

| Path | Role |
| --- | --- |
| `CMakeLists.txt` | build root; CUDA on/off switch |
| `engine/CMakeLists.txt` | `granite4` library, binaries, tests |
| `engine/src/model_config.h` | constants, C++ single source of truth |
| `engine/src/infer_main.cc` | CLI: forward / generate / serve / dump-hidden / kv-bench |
| `engine/src/forward_gpu.{h,cu}` | GPU forward: prefill, decode graphs, batched verify |
| `engine/src/eagle_gpu.{h,cu}` | EAGLE draft head, tree drafting, per-session forks |
| `engine/src/kv_pool.{h,cc}` | paged KV pool + prefix cache |
| `engine/src/kv_park.{h,cc}` | host-RAM parking tier (RAM parking) |
| `engine/src/kv_pool_controller.{h,cc}` | session ↔ pool page bookkeeping |
| `engine/src/prefill_sched.h` | chunked prefill budget arithmetic |
| `engine/src/serve_resume.{h,cc}` | session prefix watermark / resume |
| `engine/src/config_validation.{h,cc}` | spec match + structural checks |
| `engine/src/capi.{h,cc}` | C ABI metadata/status |
| `frontend/api.py` | HTTP API + validation |
| `frontend/engine_service.py` | resident engine, queue control, parking |
| `frontend/chat_template.py`, `tokenizer.py`, `tool_calls.py` | request rendering and reply parsing |
| `frontend/evidence_filter.py` | opt-in find-contradictions post-filter |
| `frontend/config.py` | constants, Python single source of truth |
| `scripts/parity_gate.py` | GPU parity gate → `.gt/parity_gate.json` |
| `tests/` | pytest suite (no CUDA needed) |
| `flake.nix` | NixOS module `granite4Rtx`, packages, checks |