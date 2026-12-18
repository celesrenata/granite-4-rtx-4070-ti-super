# Deployment runbook

> **Status (2026-11-03): deployed on gremlin-1.** `services.granite4-rtx`
> serves chat completions from the GPU engine behind a parity gate (Step 5).
> The staging/copy steps below remain the way to try an unpushed tree.

## What is true right now

- gremlin-1 runs the flake's NixOS module with a checkpoint configured. Each
  service start runs the parity gate on the GPU; on PASS the API reports
  `"inference": "available"` and answers `POST /v1/chat/completions` through
  one resident `granite4-infer serve --gpu 1` process. On FAIL the API stays
  up in its Phase-0 state (501 `inference_unavailable`) - a gate failure is
  never "fixed" into serving.
- Without `services.granite4-rtx.checkpoint` the module is still the Phase-0
  scaffold (validates requests, 501 for completions, `PrivateDevices=true`).
- No secrets are stored anywhere in this repository; do not add any as part
  of deployment.

## Target

| Item | Value |
| --- | --- |
| Remote host | `root@10.1.1.12` |
| Staging directory | `/opt/granite4-rtx-4070-ti-super/staging-<timestamp>` — clearly named, created fresh per copy |
| NixOS flake | `/etc/nixos/flake.nix` — **never a write target of the copy step** |
| Service / API port | `granite4-rtx` on `127.0.0.1:2701` on gremlin-1 (module defaults: 8080) |

**Hard rule:** the copy step writes *only* into the staging directory. The
NixOS flake is touched in a separate, later step (Step 5) and only after
explicit user approval.

## Step 1 — Local checks (all must pass before anything else)

```sh
uv run --group dev pytest            # or: python3 -m pytest
cmake -S . -B build -G Ninja -DGRANITE_ENABLE_CUDA=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

These are host-only: no GPU, no CUDA toolkit, no network access.

## Step 2 — Review the working tree

```sh
git status
git diff
git diff --staged
```

Confirm only the intended files changed.

## Step 3 — Commit / push (placeholders)

```sh
git add docs/deployment.md scripts/deploy-dry-run.sh
git commit -m "phase0: deployment runbook and dry-run script"
# PLACEHOLDER — run only after review and explicit user approval:
# git push origin <branch>
```

## Step 4 — Copy the pushed commit to the remote staging directory

Fresh, clearly named directory per copy. Ship **only the git-tracked tree
of the pushed commit**, via `git archive` (≈ 1 MB). This is deterministic
and structurally excludes everything else in the local checkout — the local
`.gt/` checkpoint (~17 GB, "Never stage this", `.gitignore:11`), `build/`,
and any future junk directory:

```sh
STAMP=$(date +%Y%m%d-%H%M%S)
REMOTE_STAGING=/opt/granite4-rtx-4070-ti-super/staging-$STAMP

ssh root@10.1.1.12 "mkdir -p '$REMOTE_STAGING'"
git archive --format=tar HEAD \
  | ssh root@10.1.1.12 "tar -x -C '$REMOTE_STAGING'"
```

- **Do not** copy into `/etc/nixos/` and **do not overwrite
  `/etc/nixos/flake.nix`**. The only write target in this step is
  `$REMOTE_STAGING`.
- The `reference/qwen3-27b-5090` submodule is a different model/GPU kept
  for layout conventions only; it is not expanded by `git archive` and is
  not needed on the RTX host. The small tracked `reference/granite/`
  Python files do ship.
- **Do not** use a raw `rsync ./` here. This checkout contains `.gt/`
  (~17 GB) and the old `--exclude '.git' --exclude 'build/' --exclude
  'reference/'` list did not cover it — a plain copy hangs (observed:
  10-minute timeout killed mid-transfer, 32 GB already sent).
- Verify the copy (read-only): sentinels plus a byte-exact sha256
  manifest, computed identically on both ends:

```sh
ssh root@10.1.1.12 "test -f '$REMOTE_STAGING/CMakeLists.txt' && test -f '$REMOTE_STAGING/frontend/api.py' && echo copy-ok"

TMP=$(mktemp -d); git archive --format=tar HEAD | tar -x -C "$TMP"
( cd "$TMP" && find . -type f | sort | xargs -n50 shasum -a 256 | sort ) > /tmp/m_local.txt
ssh root@10.1.1.12 "( cd '$REMOTE_STAGING' && find . -type f | sort | xargs -n50 sha256sum | sort )" > /tmp/m_remote.txt
diff /tmp/m_local.txt /tmp/m_remote.txt && echo manifest-ok
rm -rf "$TMP"
```

Expected: every tracked file of the commit (recompute at copy time with
`git ls-files`; the tree has grown well past the original 90-file scaffold —
the `reference/qwen3-27b-5090` gitlink is the one entry `git archive` does
not expand). `diff` must be empty.

## Step 5 — Flake integration

The host flake (`/etc/nixos/flake.nix` on gremlin-1) takes this repo as the
`granite4` input and enables the module:

```nix
granite4.nixosModules.granite4Rtx
({ ... }: {
  services.granite4-rtx = {
    enable = true;
    package = granite4.packages.${system}.api;
    enginePackage = granite4.packages.${system}.engine-cuda;
    checkpoint = "/opt/granite4-rtx-4070-ti-super/ckpt";  # BF16 safetensors + tokenizer
    maxContext = 8192;            # positions per request (160 KiB VRAM each, bf16 KV)
    kv8 = true;                   # int8 KV cache (opt-in; ~52% less KV VRAM, gate stays bf16)
    # 64K context per request needs int4 KV and a quantized EAGLE draft KV
    # instead; the measured best balance on gremlin-1 is 3 x 64K slots on a
    # 120K pool ("Serve config balance" below):
    #   kv4 = true; maxContext = 65536; sessions = 3; kvPoolTokens = 122880;
    #   eagle.draftKv = 4;
    listenAddress = "127.0.0.1";
    listenPort = 2701;
  };
})
```

What the module does with a checkpoint:

| Unit step | What runs |
| --- | --- |
| `ExecStartPre` | remove the previous gate artifact, then `granite4-parity-gate --gpu --mode teacher-forced --reference <api>/lib/reference/granite/parity_ref.json` (one GPU forward, ~10 s); writes `/var/lib/granite4-rtx/parity_gate.json` on PASS and `parity_report.json` always. A failing gate does not fail the unit (`-` prefix). |
| `ExecStart` | `granite4-api` with `GRANITE4_GATE` / `GRANITE4_MAX_CONTEXT`; on a passing GPU gate it starts the resident engine in the background (load + warm-up ~8 s) |
| `/v1/models`, `/metrics` context | `context_length` and `max_model_len` (vLLM name) report the served per-request window (`GRANITE4_MAX_CONTEXT`, e.g. 65536); `native_context_length` and `architecture.max_context_length` stay the checkpoint's 131072 |
| sandbox | `ProtectSystem=strict`, `ProtectHome`, `NoNewPrivileges`, `DevicePolicy=closed` with only the NVIDIA device nodes allowed, `StateDirectory=granite4-rtx` |

The gate (`scripts/parity_gate.py`) compares the engine against a shipped
fp32 transformers greedy reference for "The capital of France is" (24
tokens), teacher-forced: each position passes when the reference token is the
engine's top-1 or within `gate.ulpTolerance` (default 2) bf16 ULPs of it;
`gate.minMatch` (default 1.0) of positions must pass. On gremlin-1: 24/24
within 2 ULP, 21/24 exact top-1 (the three misses are two exact bf16 ties and
one 2-ULP gap). Free-running token matching is still available
(`--mode free`, the original P3 gate) for the f32 host oracle; for the bf16
GPU path one near-tie would flip the rest of the sequence.

KV8 (int8 KV storage) is opt-in per deploy with `kv8 = true` (the NixOS
module then sets `G4_KV8=1` in the unit environment). The unit environment is
shared by `ExecStartPre` (the gate) and `ExecStart` (the API + its serve
engine), so the gate pins `G4_KV8=0` in its own engine subprocesses
(`scripts/parity_gate.py`, `_gate_env`): the gate always validates the bf16
*arithmetic* path, and a `kv8` deploy only switches the serve engine's KV
*storage*.

What KV8 buys (measured on gremlin-1, `docs/memory.md` "Measured KV8 A/B"):
the KV pool is 82.5 KiB/pos (80 KiB int8 codes + 2.5 KiB per-row scales) vs
164 KiB/pos bf16 (160 KiB codes + the 4 KiB/pos split-attention compact
prefix) — ~48% smaller, so a larger context pool fits — at the cost of
prefill +3.7…13.9% and decode −1.9…3.5% tok/s: a *capacity* win, not a
speed win. Quality: the teacher-forced bf16-vs-int8 comparison flips the
argmax only on 1-ULP near-ties (23/24 identical, every position within 2 ULP
on the gate prompt). The int8 round-trip error is also bounded by the kernel
unit tests.

`G4_KV8=4` / `kv4 = true` (per-row-scale int4, 2 codes/byte) goes
further: 42.5 KiB/pos (40 KiB packed codes + 2.5 KiB scales, ~74% smaller
than bf16). It is the only KV format that lets the full 131072-position
reader pool fit a 16 GiB card alongside the FP8 weights for the *greedy*
path: 131072 positions × 42.5 KiB = **5436 MiB** of KV, which sits under
the ~16376 MiB card alongside the ~9.2–9.8 GiB weights/scratch floor
(see `docs/memory.md`, "Q4_0-KV (int4) footprint"). Serve-level A/B
(measured on a freed gremlin-1, `scripts/kv8-ab-bench.sh 4`): int4 holds
~122 KiB/pos less than bf16 (~1.5× int8's saving, ~2× the positions for
the same budget) but is **slower, not faster** — prefill +6.7…24.8%
(worse than int8's +3.7…13.9%, the penalty grows with context) and decode
−1.8…3.1% t/s (tracking int8). Pick int8 when latency matters and the pool
fits int8 (~64K positions: 64K × 1 or 32K × 2); pick int4 only when the context pool must exceed what int8 can hold.
The speculative EAGLE drafter keeps its own persistent KV, which scales
with the pool and is a separate budget — at 131072 positions the draft
head's bf16 KV alone is ~537 MiB, which OOMs the 131K int4-reader config
(the head dies on its last allocation, "eagle head: rope tables").
`G4_DRAFT_KV` quantizes that draft KV (16 = bf16, the default; 8 = Q8_0;
4 = Q4_0), reusing the reader's int8/int4 append + split-KV attention
kernels; both quantized widths require the split-attention shape
(d==128, Hq==4*Hk) and fall back to bf16 otherwise. Measured fit on
gremlin-1 (int4 reader pool @ 131072, r8 head, 1 session):

| draft KV | mem used | free |
| --- | ---: | ---: |
| 16 (bf16) | **OOM** | — |
| 8 (int8) | 15795 MiB | 233 MiB |
| 4 (int4) | 15667 MiB | 361 MiB |

with the default path unchanged (bf16 draft @ 32768: 15359 MiB, the live
footprint). Drafts are still target-verified in full precision, so a
quantized draft KV can only lower the acceptance rate, never change the
output. Measured quality (int4 reader @ 32768, r8 head, eagle_k=4, 3
prompts × 120 tokens):

| draft KV | accept rate | speedup | output |
| --- | ---: | ---: | --- |
| 16 (bf16) | 0.161 | 1.594× | ref |
| 8 (int8) | 0.161 | 1.592× | byte-identical |
| 4 (int4) | 0.159 | 1.581× | byte-identical |

So int8 draft KV is lossless (same accept rate as bf16) and int4 costs
~1% acceptance — negligible. The per-row int4 error is ~16× the int8
one, yet the draft KV cache only ever holds the current request's
*generated* tokens (a 1-layer head, not the long reader context), so
the quantization error stays small and barely moves the accept rate.
`G4_DRAFT_KV=8` is the lossless 131K default; `4` is the headroom
option if you need the last ~128 MiB.

### Serve config balance (gremlin-1, 2026-11-09)

Speed vs concurrency vs KV pool size, one build (the oversubscription fix
below), r12 head, eagle k 4, `G4_DRAFT_KV=4` unless noted, GPU free:
`scripts/serve_balance_matrix.sh` (`serve_balance_bench.py` per config).
Short = 12 chat prompts x max 256 (eos), aggregate tok/s incl. prefill;
prefill = a fresh 30K / 60K-token prompt; decode = 256 tokens resumed on it
(steady state); VRAM per `nvidia-smi` for the engine process.

| Config (kv, slots x context, pool) | VRAM load / peak MiB | short x1 | short x all slots | prefill 30K / 60K | decode 60K |
| --- | ---: | ---: | ---: | ---: | ---: |
| KV8, 2 x 32K, 64K, bf16 draft (old deploy) | 15218 / 15706 | 138.5 | 245.4 (x2) | 14.6 s / — | — |
| KV8, 2 x 64K, 64K | 15086 / 15846 | 141.5 | 241.3 (x2) | 14.7 s / 45.1 s | 38.0 |
| KV8, 2 x 64K, 72K | 15758 / OOM | — | — | — | — |
| KV4, 2 x 64K, 128K | 15314 / 16016 | 125.4 | 226.5 (x2) | 19.1 s / 62.8 s | 39.0 |
| KV4, 3 x 64K, 96K | 14106 / 14884 | 124.8 | 308.6 (x3) | 19.2 s / 62.8 s | 40.2 |
| **KV4, 3 x 64K, 120K** (deployed) | 15150 / 15954 | 126.0 | 311.6 (x3) | 19.1 s / 62.8 s | 40.3 |
| KV4, 3 x 64K, 128K | 15498 / EAGLE OOM | — | — | — | — |

Read:

- KV8 is the faster format (prefill ~25-28% less time, short chats +9-13%)
  but costs **82.5 KiB/pos** in the live arena (5.80 GiB for 73728
  positions; the 78.2 KiB/pos above is the bf16-int8 *delta*), so its pool
  tops out at 64K on this card: two 64K slots on it hold one long
  conversation at a time, and two long agents evict each other every turn
  (a 60K re-prefill is ~45 s).
- KV4 decodes long contexts as fast as KV8 (decode 60K: 39-40 vs 38 tok/s)
  and holds 2x the positions, so the pool can be *oversubscribed*: 3 x 64K
  slots on 120K uses less VRAM than 2 x 64K on 128K, keeps two ~55K agents
  resident at once (stress: two 55K conversations + a short chat in flight
  together, 123 s, no error), and adds a third slot (+38% aggregate on short
  chats). Each slot costs ~184 MiB plus its EAGLE buffers; the EAGLE prompt
  feature buffer is `2 B x hidden x maxContext` (512 MiB at 64K).
- Decode at 30K swings 34-50 tok/s between runs of the same config: EAGLE
  acceptance is ~0.07-0.09 on long contexts and its plain/draft policy flips.
- eagle k 4 vs 5 is identical (tree drafting uses its tuned trees).

Oversubscription fix: before it, a request whose pages were short evicted
the least recently used other session *even while it was generating*, so
both requests ran on the same pages (`scripts/serve_oversub_check.py`: the
old engine fails with `eagle: tree head failed`). Running sessions are now
never evicted; the request waits in the queue until one finishes, and
outputs equal the sequential run token for token (KV4, KV8, plain).

Deploy a pushed commit:

```sh
ssh root@10.1.1.12 'cd /etc/nixos && nix flake update granite4 && \
  nixos-rebuild build --flake .#gremlin-1 && \
  nix store diff-closures /run/current-system ./result && \
  nixos-rebuild switch --flake .#gremlin-1'
```

Try an unpushed tree (Step 4 copy at `$D`, committed in a throwaway git repo):
`nixos-rebuild build --flake .#gremlin-1 --override-input granite4 git+file://$D`
then `./result/bin/switch-to-configuration test` (not added to the boot menu).

## Step 6 — Verification

```sh
ssh root@10.1.1.12 'journalctl -u granite4-rtx -b -o cat | grep -E "PARITY|engine ready"'
# -> PARITY PASS (min-match 100.0%) ... granite4: GPU engine ready
ssh root@10.1.1.12 'curl -s 127.0.0.1:2701/health'      # "inference":"available"
ssh root@10.1.1.12 "curl -s -X POST 127.0.0.1:2701/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{\"model\":\"granite-4.2-8b\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Answer in one sentence.\"}]}'"
# -> "The capital of France is Paris.", finish_reason "stop", ~0.23 s
ssh root@10.1.1.12 'cat /var/lib/granite4-rtx/parity_report.json'   # per-position detail
```

Full live check (25 assertions: endpoints, answers, determinism, limits,
validation, 8 concurrent requests; stdlib only):

```sh
scp scripts/service_smoke.py root@10.1.1.12:/tmp/
ssh root@10.1.1.12 'nix shell nixpkgs#python3 -c python3 /tmp/service_smoke.py'
# -> 25/25 passed
```

Request limits on the GPU path: `max_tokens` defaults to 1024 and is capped
at `maxContext - prompt_tokens` minus the EAGLE reserve (`eagle_k + 1` when
the draft head is on); a prompt longer than the context is a 400
`context_length_exceeded`. Generation stops at the checkpoint's
`eos_token_id` (`<|im_end|>`), which is counted in `completion_tokens` but
not included in the text.

## Step 7 — Rollback

In reverse order, least destructive first:

```sh
# 1. Roll back to the previous NixOS generation:
ssh root@10.1.1.12 "sudo nixos-rebuild --rollback"
# 2. Stop the service if it should not keep running:
ssh root@10.1.1.12 "sudo systemctl stop <service>"
# 3. Remove the staging copy only after the rollback is confirmed
#    and the user approves:
ssh root@10.1.1.12 "rm -rf '$REMOTE_STAGING'"
# 4. If the local commit itself was the problem, revert it locally:
git revert <commit>
```

Rollback relies on NixOS generations; it must never require hand-editing
`/etc/nixos/flake.nix` back.

## Fixed box issue: `nvidia-smi` segfaulted (patchelf, 2026-11-03)

`nvidia-smi`, `nvidia-powerd` and `nvidia-cuda-mps-control` from the 615.78.08
driver package crashed in `ld-linux-x86-64.so.2` before `main` ("error 7" =
write fault at 0x401568). Cause: nixpkgs' driver builder rewrites the
binaries' interpreter and RUNPATH with patchelf 0.18/0.19, which moved
`.dynamic` into a LOAD segment that is mapped read-only; ld.so writes
`DT_DEBUG` there at startup. Making that segment writable, or re-patching the
untouched `origBin/` copies with patchelf 0.15, fixes it (the earlier
PKU/kernel theory was wrong). gremlin-1's `modules/graphics.nix` now
overrides the driver package's `postFixup` to re-patch those binaries with
`nixpkgs-stable`'s patchelf (0.15.2); the kernel module derivation is
unchanged. Drop the override once nixpkgs ships a patchelf that keeps
`.dynamic` writable (check: `nvidia-smi -L` on a build without it).

## P2 — GPU re-verification (gremlin-1)

The flake's `packages.x86_64-linux.engine-cuda` compiles the full sm_89
engine (kernels, `granite4-kernel-test`, `granite4-kernel-bench`) and runs
every ctest suite *except* `kernels_device` — the device *run* needs the host
driver's `libcuda` and a live GPU, which a build sandbox cannot reach. On the
GPU box it is one command each (binaries ship in the package's `bin/`):

```sh
ssh root@10.1.1.12 "granite4-kernel-test"     # "all device kernel tests passed"
ssh root@10.1.1.12 "granite4-kernel-bench"    # JSON: measured read/copy GB/s + roofline note
```

`granite4-kernel-bench` prints the measured bandwidth baseline (the P2 exit
criterion: measured, not assumed). Per the cross-phase rule, the numbers are
not committed to this repo before P4; they are reproducible from the binary
with the commands above.

## P5.1 Stage 1: prepared, NOT applied (standard-reader memory contract)
Status: written for review. Nothing here was applied to gremlin-1; /etc/nixos/flake.nix and `hosts/gremlin-1/granite4-rtx.nix` were only read. The user decides whether it ships. Evidence: `p5-1.md` (Stage 1), `p5-1-results/s1/`.
Prerequisites that do not exist yet:
1. The p5-1 flags (`G4_ATTN_SPLIT_TPS`, `G4_SELFCHECK_PREFILL`, `G4_MIN_RESERVE_MIB`, the strict forward under `G4_REQUIRE_PREFILL_SCRATCH`) exist only on branch p5-1 (commit 09e0ca9 and later). The production engine (`granite4-engine-cuda` from main) ignores them, so the unit settings below do nothing until the `granite4` flake input in `/etc/nixos/flake.nix` points at a commit that contains them. Moving that pin is a `nix flake lock` change in the host repo, made through the normal rebuild, not by editing the file in place on the box.
2. Stage 1's open question about the API: with `G4_MIN_RESERVE_MIB` or `G4_REQUIRE_PREFILL_SCRATCH=1` refusing the engine, the API stays up, `/health` stays ok and every request returns 500 (`p5-1.md` section 4). Decide whether that is acceptable or whether `/health` or the unit must change first.
Prepared diff for `hosts/gremlin-1/granite4-rtx.nix` (the module has no per-engine environment option, so the settings go in the systemd environment, which merges with the module's):
```diff
       kv5 = true;
-      maxContext = 147456;     # positions per request: the checkpoint window (2026-11-10)
-      sessions = 1;
-      kvPoolTokens = 147456;   # < 3 x 131072: oversubscribed on purpose; ...
+      maxContext = 65536;      # P5.1 S1 reader profile; needs G4_ATTN_SPLIT_TPS below
+      sessions = 3;
+      kvPoolTokens = 139264;   # P5.1 S1 R6: largest pool with reserve >= 512 MiB under the worst workload (803-831 MiB)
       eagle = { ... unchanged ... };
     };
+    # P5.1 S1 (engine from a commit that has the flags). Engine units for G4_MIN_RESERVE_MIB are cudaMemGetInfo MiB.
+    systemd.services.granite4-rtx.environment = {
+      G4_ATTN_SPLIT_TPS = "9";               # outputs independent of max-context (65,536 vs 147,456: 0 of 60 differ)
+      G4_REQUIRE_PREFILL_SCRATCH = "1";      # refuse to start / refuse the per-position fallback
+      G4_SELFCHECK_PREFILL = "1";            # real 2,049-token prefill at startup on every session, reports the reserve
+      G4_MIN_RESERVE_MIB = "256";            # refuse below 256 MiB engine-unit reserve (about 527 MiB at the worst workload)
+    };
```
Staging check before any switch (GPU window, Granite stopped, staging dir only): `scripts/p5_1_s1_analyze.py` and the host scripts in `p5-1-results/s1/host-scripts/` reproduce the sweep; expect `selfcheck {"prefill_ok":true,...,"reserve_mib":528}` in the engine log and `ready` with `"sessions":3`.
Behaviour changes the user will see: one conversation can hold at most 65,536 positions (today 147,456); three conversations can be resident (today one); a conversation that interleaves with others resumes in about 1.2 s instead of re-prefilling (P5.0, 3 sessions); a start that cannot meet the reserve fails visibly in the engine log instead of serving 52 s requests.
Rollback (no hand edit of /etc/nixos/flake.nix): `ssh root@10.1.1.12 "nixos-rebuild switch --rollback"` returns to the previous generation (810 at the time of writing, whose unit has sessions 1, pool 147,456, max-context 147,456 and none of the new variables). If only the settings are to be undone, revert the diff above in the host repo and rebuild. `systemctl status granite4-rtx` and `curl localhost:2701/health` confirm the restore; remove any `granite-restore-guard` timer left from a measurement window.
## P5.1 final recommended production shape: prepared, NOT applied
Status: written for review, supersedes the Stage 1 diff above (it adds the Stage 3 flags). Nothing was applied to gremlin-1. `/etc/nixos/flake.nix` and `hosts/gremlin-1/granite4-rtx.nix` were not edited. Production activation needs the user's explicit approval. Evidence: `p5-1.md` (Final summary, Stages 1, 3a, 3b), `p5-1-results/`.
Prerequisites:
1. The engine must come from a Granite commit that contains the flags (Granite main after the P5.1 merge). The current `granite4` flake input predates them, and the unit settings below are ignored by the production engine until the input is moved. Moving the input is a `nix flake lock` change in the host repo through the normal rebuild, not an in-place edit on the box.
2. Before switching, run one staging window (Granite stopped, staging dir only, `/root/p5-1-stage/`, `scripts/host_gpu_session.sh begin` and `end`): start the exact settings below on a staging port, expect `selfcheck {"prefill_ok":true,...}` and `ready` with `"sessions":3` in the engine log, run the Stage 1 worst workload, and check that the reserve is at least 512 MiB. The full stack (R6 plus the three Stage 3 flags) has not been measured under that workload; only each piece alone was.
3. The `/health` question from Stage 1 is closed in the P6 frontend: an engine that refuses to start or dies makes `/health` return 503 and chat requests return 503 (`engine_unavailable` or `engine_failed`), and the API process exits with code 3 when the engine cannot start, so systemd restarts the unit (module: `StartLimitBurst = 5` in `StartLimitIntervalSec = 600`, `Restart = on-failure`, `RestartSec = 5`). The 501 `inference_unavailable` answer while the parity gate has not passed is unchanged. This needs the P6 frontend, which is in the same commit as the new engine flags.
Prepared diff for `hosts/gremlin-1/granite4-rtx.nix`:
```diff
       kv5 = true;
-      maxContext = 147456;
-      sessions = 1;
-      kvPoolTokens = 147456;
+      maxContext = 65536;      # needs G4_ATTN_SPLIT_TPS below (outputs equal to 147,456 on 60 of 60 prompts)
+      sessions = 3;
+      kvPoolTokens = 139264;   # R6: reserve 803-831 MiB under the worst workload
       eagle = { ... unchanged ... };
     };
+    systemd.services.granite4-rtx.environment = {
+      G4_ATTN_SPLIT_TPS = "9";
+      G4_REQUIRE_PREFILL_SCRATCH = "1";
+      G4_SELFCHECK_PREFILL = "1";
+      G4_MIN_RESERVE_MIB = "256";       # engine units (cudaMemGetInfo MiB)
+      G4_PREFILL_ATTN_VEC = "1";        # 3a, bit-identical, 5.08% shorter 32K prefill
+      G4_PREFILL_GEMM_BM = "128";       # 3b, bit-identical, 3.95% on top
+      G4_PREFILL_ALIAS = "1";           # 3b, bit-identical, +12 MiB reserve
+    };
```
Not in the diff on purpose: `G4_PREFILL_BUDGET` (chunked prefill failed bit-identity on resumed EAGLE turns), `G4_PREFILL_FP8` (quality non-inferiority not shown), `G4_PREFILL_CHUNK` (512 stays), any KV format change (bf16 and int8 do not fit at this pool).
Behaviour the user will see: one conversation holds at most 65,536 positions (today 147,456); three conversations stay resident; an interleaved conversation resumes in about 1.2 s instead of a 9.2 s re-prefill; the cold 32K task is about 6.7% shorter; a start that cannot meet the reserve fails in the engine log, `/health` returns 503 and the unit is restarted by systemd up to the start limit, instead of serving slow requests. A second reader's cold 32K prefill still stalls the first reader's decode for about 11.6 s because chunked prefill is not enabled.
To keep today's single-conversation shape and take only the speed flags, keep `maxContext = 147456`, `sessions = 1`, `kvPoolTokens = 147456` and set only the three `G4_PREFILL_*` flags. That shape has a reserve of 417 to 485 MiB, below the 512 MiB rule, and `G4_REQUIRE_PREFILL_SCRATCH` and the self-check should not be set with `G4_MIN_RESERVE_MIB=256` there (it refuses: reserve 116 in engine units).
Rollback (no hand edit of `/etc/nixos/flake.nix`):
1. `ssh root@10.1.1.12 "nixos-rebuild switch --rollback"` returns to the previous generation (810 at the time of writing: sessions 1, pool 147,456, max-context 147,456, none of the new variables).
2. If only the settings are to be undone, revert the diff in the host repo and rebuild; to move the engine back, restore the previous `granite4` input in the lock file.
3. Confirm: `ssh root@10.1.1.12 'systemctl is-active granite4-rtx; curl -s localhost:2701/health; systemctl list-timers'` shows active, `"status":"ok"` and no `granite-restore-guard` timer. Remove any such timer left from a measurement window.

## P6 serving options (host-side code, nothing applied to the live unit)
- **Prefix cache stays ON in the shipped reader profile.** `G4_FORCE_REPREFILL` is not set by default (setting it makes every turn re-prefill; engine/src/infer_main.cc). Cache-off stays a one-line option: `services.granite4-rtx.extraEnvironment.G4_FORCE_REPREFILL = "1";`. With the cache on, K5:V4 risk accuracy depended on request order in P5.1 Stage 4a (0.575 to 0.775); P6 measures both configurations, latency and accuracy sensitivity, and reports them in `docs/p6.md`.
- **Fail closed.** See prerequisite 3 above. `GRANITE4_WATCHDOG_S` (default 2) is the seconds between engine checks; the watchdog retries a dead engine every interval, and a start that fails is final for the process (exit code 3).
- **Evidence post-filter, default off.** Module option `services.granite4-rtx.evidenceFilter = "off" | "f0" | "f1"` sets `GRANITE4_EVIDENCE_FILTER`. When on, a reply to a find-contradictions request (the last user message has `OPERATION: find-contradictions` and `<<<EVIDENCE ...>>>` blocks) has the findings the filter rejects removed and the JSON object re-serialised (compact, other fields kept); a reply with every finding removed is `{"findings":[],"unknowns":[...]}`. Any other request, a reply without a findings object, a reply with nothing to drop, and any filter error leave the reply byte-identical. Evidence for the filter: `p5-1.md` Stage 4d (c9 only; no claim beyond c9).
- **Env plumbing.** `GRANITE4_MAX_CONTEXT`, `GRANITE4_SESSIONS`, `GRANITE4_KV_POOL_TOKENS` and the eagle settings come from module options (`maxContext`, `sessions`, `kvPoolTokens`, `eagle.*`). The engine flags of the shipped shape (`G4_ATTN_SPLIT_TPS=9`, `G4_REQUIRE_PREFILL_SCRATCH=1`, `G4_SELFCHECK_PREFILL=1`, `G4_MIN_RESERVE_MIB`, `G4_PREFILL_ATTN_VEC=1`, `G4_PREFILL_GEMM_BM=128`, `G4_PREFILL_ALIAS=1`) have no module option of their own and go through `services.granite4-rtx.extraEnvironment` (attribute set of strings, default empty, added in P6 Stage 4; `systemd.services.granite4-rtx.environment` also works). The module sets none of them by itself, so defaults are unchanged.

## P6 Stage 4: applied on gremlin-1 (2026-11-30, NixOS generation 811)
Status: **applied and verified.** The shipped reader shape runs on gremlin-1 since 2026-11-30 09:53 UTC. Raw evidence: `docs/p6-results/activation/` (README there has the numbers). Prefix cache ON; `G4_FORCE_REPREFILL` is not set.
What was applied (host repo `/etc/nixos`, branch `dev`, commit bdac5cf, **local commit only, not pushed**; the host deploys from this working tree and pushing to `origin` (`celesrenata/nixos-k3s-configs`) is the user's call):
- `flake.nix`: input `granite4` changed from `github:celesrenata/granite-4-rtx-4070-ti-super` (rev 9b0371c) to `path:/opt/granite4-rtx-4070-ti-super/engine-src/p6-c5ca3ab`, a `git archive` of Granite commit c5ca3ab (tracked files only, `MANIFEST.sha256` beside it, 3,314 files; the same list is in `docs/p6-results/activation/engine-src-MANIFEST.sha256`). `flake.lock` updated for `granite4` only (`nix flake update granite4`). The engine builds through Nix with `CMAKE_CUDA_ARCHITECTURES 89` (explicit sm_89); the build ran the non-GPU ctest suites.
- `hosts/gremlin-1/granite4-rtx.nix`: `sessions = 3`, `kvPoolTokens = 139264`, `maxContext = 65536`, and `extraEnvironment` with `G4_ATTN_SPLIT_TPS=9`, `G4_REQUIRE_PREFILL_SCRATCH=1`, `G4_SELFCHECK_PREFILL=1`, `G4_MIN_RESERVE_MIB=256`, `G4_PREFILL_ATTN_VEC=1`, `G4_PREFILL_GEMM_BM=128`, `G4_PREFILL_ALIAS=1`. Not set: `G4_FORCE_REPREFILL`, `G4_PREFILL_BUDGET`, `G4_PREFILL_FP8`.
- Granite `flake.nix`: new module option `services.granite4-rtx.extraEnvironment` (commit c5ca3ab). Timestamped backups of the three host files: `*.bak-p6act-20261130-094544`.
Side effect of the same switch: the host working tree already had an unrelated pending commit (c57b224, curl on the PATH of `arcforge-audio-model-fetch.service`), so that one-shot unit was restarted. `prometheus-nut-exporter.service` has been failed since boot (gen 810 as well: `flag 'nut.vars_enable' cannot be repeated`), which makes `switch-to-configuration` return 4 on every switch; it is not part of this change.
Verified after the switch: `/health` ok with `inference: available`; parity gate PASS (24/24 within 2 ULP, the gate runs with the new engine `bnhrcjz4...`); smoke request answered "Paris"; unit environment as above and no `G4_FORCE_REPREFILL`; no Xid in `journalctl -k`; reserve 811 to 847 MiB in five worst-workload runs and 915 MiB in the two accuracy runs (limit 512).
Rollback, dry-checked before the switch and exercised once for real (a first switch attempt was rolled back automatically because `nixos-rebuild` returned 4 for the pre-existing failed unit; generation 810 came back healthy in 12 s):
1. `nix-env -p /nix/var/nix/profiles/system --switch-generation 810 && /nix/var/nix/profiles/system/bin/switch-to-configuration switch` (or `nixos-rebuild switch --rollback` from 811), then restore the three files from the `.bak-p6act-20261130-094544` copies (or `git -C /etc/nixos revert bdac5cf`) so the working tree matches the running generation.
2. Env-only rollback: remove `extraEnvironment` and restore `sessions = 1`, `kvPoolTokens = 147456`, `maxContext = 147456`, then `nixos-rebuild switch`.
3. Confirm with `systemctl is-active granite4-rtx; curl -s localhost:2701/health; systemctl list-timers | grep granite-restore-guard`. No garbage collection and no deletion of generations or weights was done. `/health` returns 200 for about 20 s while the engine loads (see FEAT-002 review).
Cache-off, one line: `services.granite4-rtx.extraEnvironment.G4_FORCE_REPREFILL = "1";`. It was measured as a diagnostic arm in Stage 2 and Stage 3 (cached 32K follow-up 38.13 s against 6.27 s with the cache on; order sensitivity of risk accuracy 0 with the cache off); the live shipped unit was not run cache-off.
## P6 final state (2026-11-30)
gremlin-1 stays on NixOS generation 811 (Stage 4 above); no later P6 stage changed the live unit. Chunked prefill (`G4_PREFILL_BUDGET`, Stage 5) and FP8 prefill (Stage 6, branch `p6-fp8` only) were qualified in staging windows and are not applied; chunked prefill is available as an opt-in env line through `services.granite4-rtx.extraEnvironment` and failed the throughput criterion, FP8 is not in the shipped engine tree. The host commit bdac5cf in `/etc/nixos` is local and not pushed. See `p6.md` for the decision list.

## Release pin (2026-11-30, NixOS generation 812)
The live engine is built from the `github:` source of Granite commit c5ca3ab (`c5ca3ab4ed281524a3b653243eb204292b9e13b5`, tag `granite-gen812-p6`), pinned by rev and narHash in `/etc/nixos/flake.lock` (host commit 3009929 on branch `dev`). The `path:` copy under `/opt/granite4-rtx-4070-ti-super/engine-src/` is no longer referenced. The github source has the same narHash as the old git archive (`sha256-YKAVQDfnJELF+Q5Y564kDhMOAPF0hY500grxM/WblAE=`), so the system toplevel is the same store path as generation 812 and the pin changed nothing live: no rebuild, no switch, no Granite restart (same PID as before).
Granite `main` (1a1e8b2 and later) is ahead of c5ca3ab in `engine/` and `frontend/` (flag-gated chunked prefill `G4_PREFILL_BUDGET`, default off, plus the P5.1 scheduler changes). Production deliberately stays on c5ca3ab. Moving to `main` needs a new pin, a parity gate and a device-test window.
Rollback: `nixos-rebuild switch --rollback` goes to generation 811, and 810 is the pre-P6 shape (generations are kept). Env-only rollback is in the Stage 4 section above. A backup of `/etc/nixos` from before the pin is in `/root/backups/` on the host.
Not part of `main`: branches `p5-1` (unmerged Stage 2/3c work) and `p6-fp8` (FP8 prefill, not shown non-inferior) are local only.

## Release pin (NixOS generation 813)
The live engine and API are built from the `github:` source of Granite commit 030cb67 (`030cb673ea8ac8e8f0e54035e6e26f3e80bf04ef`, tag `granite-gen813-models-ctx`), pinned by rev and narHash in `/etc/nixos/flake.lock`. The change over the previous pin is `/v1/models` and `/metrics` reporting the served context window (`frontend/api.py`); the engine is unchanged.
Previous pin: `c5ca3ab4ed281524a3b653243eb204292b9e13b5`, tag `granite-gen812-p6` (generation 812).
Rollback: `ssh root@10.1.1.12 "nixos-rebuild switch --rollback"` returns to generation 812. Then restore the backed-up `/etc/nixos/flake.nix` and `/etc/nixos/flake.lock` so the working tree matches the running generation. Confirm with `systemctl is-active granite4-rtx; curl -s localhost:2701/health`.

### Applied: generation 813 (2026-11-30) and follow-up note
Activated on gremlin-1 from the host commit `c163818` (branch `dev`, pushed). The engine store path changed (`bnhrcjz4…` to `3xpd1ammlnqfj2x1w03gxjqxiabzr56d-granite4-engine-cuda-0.0.1`) and the CUDA engine was rebuilt, although `engine/` did not change. Restart list: `granite4-rtx` and `polkit` (the polkit restart trigger is derived from `system-path`, which contains the Granite packages), `dbus-broker` reloaded. Checks after the switch: parity gate PASS (24/24 within 2 ULP), self-check reserve 540 MiB (same as every earlier start), `/v1/models` shows `max_model_len` 65,536, a fixed greedy prompt gave the same reply before and after.
Follow-up (a recommendation, not a change): the engine derivation's `src` is the whole flake source, so a frontend-only or docs-only commit rebuilds CUDA and restarts polkit. Restrict the engine derivation's `src` (and the related build inputs) to `engine/` (for example with `lib.fileset`), so such commits keep the engine store path. Needs a new Granite commit and pin.
Rollback: `nixos-rebuild switch --rollback` returns to generation 812; then restore `/root/nixos-backup-20261130-151715/flake.nix` and `flake.lock` into `/etc/nixos` (or `git revert c163818`).

### Generations 814–816 (not recorded in this runbook)
The live unit moved from generation 813 (3 sessions, pool 139,264) to
**generation 816** (maxContext 65536, sessions 2, kvPoolTokens 131072,
K5:V4, EAGLE k4 draftKv 4) between 2026-11-30 and 2026-12-04. Generations
814 and 815 and the config change itself were applied on the host without
a release-pin entry here; the 816 state is evidenced by the host-state
snapshots under `docs/ram-parking-results/window*/` (`system-816-link`) and
the RAM-parking preparation below, which captured the live environment from
the running 816 unit. The engine source pin for 816 was not recorded; the
next release pin should re-state it.

## RAM parking: prepared, NOT applied
Branch `ram-parking`. Nothing here was applied to gremlin-1: no `nixos-rebuild`, no edit under `/etc/nixos`. The live unit is still generation 816 (maxContext 65536, sessions 2, kvPoolTokens 131072, K5:V4, EAGLE k4 draftKv 4). Design and numbers: [ram-parking.md](ram-parking.md); results under `docs/ram-parking-results/` (`RES/`).

Exact option values (for the host's `/etc/nixos`, applied by the user):
```nix
services.granite4-rtx = {
  maxContext = 131072;
  sessions = 2;
  kvPoolTokens = 131072;
  kv5 = true;
  eagle = { /* unchanged: head, k = 4, draftKv = 4 */ };
  kvPark = { hostMiB = 12432; queueTimeoutSeconds = 900; queueMax = 32; };
};
```
Environment that must stay (captured from the live engine process on 2026-12-04, `/root/ram-parking-stage/pre/live-engine-environ.txt` on gremlin-1; set through `extraEnvironment` / the module): `G4_ATTN_SPLIT_TPS=9`, `G4_DRAFT_KV=4`, `G4_KV8=5`, `G4_MIN_RESERVE_MIB=256`, `G4_PREFILL_ALIAS=1`, `G4_PREFILL_ATTN_VEC=1`, `G4_PREFILL_GEMM_BM=128`, `G4_REQUIRE_PREFILL_SCRATCH=1`, `G4_SELFCHECK_PREFILL=1`. The module adds `GRANITE4_KV_PARK_MIB=12432`, `GRANITE4_QUEUE_TIMEOUT_S=900`, `GRANITE4_QUEUE_MAX=32`. `LimitMEMLOCK=infinity` is already set by the unit. The test engines ran these values with only `--max-context 131072 --kv-pool-tokens 131072 --kv-park-mib 12432 --queue-control` changed.

What was measured with this shape (gremlin-1, GPU windows 3 and 4, `RES/e2e/summary.json` `all_ok: true`): startup self-check reserve 858 MiB (minimum 256); boot including the 214 s self-check 226 s; host store allocation about 2.8 s; engine RSS 22.8 GB; 100K / 118K first turns 68.3 s / 91.5 s; resumed turns 3.7-4.3 s with no re-prefill; output ids equal to the parking-off reference for all eight turns. Estimate: the host had about 63 GiB available when planned, so the 12,432 MiB store plus the engine fits; free memory was not re-measured with parking on.

What the user sees:
- Two conversations of 100K+ tokens each keep their cache. Switching between them costs about 0.7-0.8 s of copy per turn (measured). Without parking the idle one is dropped and re-prefills (68-92 s at these sizes, measured as the first-turn times above).
- A request that cannot start (the other session is generating) waits. Measured wait for a simultaneous pair: 4.4 s. `/health` stays 200 `ok`.
- After `queueTimeoutSeconds` (900 s) the waiting request gets HTTP 503 `queue_timeout` with `Retry-After: 30`; the engine is not restarted. The 33rd waiting request gets 503 `queue_full` at once, `Retry-After: 30`. Measured with a 5 s timeout: 503 after 5.003 s, the running request finished, a later request succeeded (`RES/e2e/S2.json`).
- `GET /metrics` gains `kv_parking` (host MiB used and capacity, parked pages, parks, restores, drops, park and restore times and GB/s, per-session resident and parked pages) and `queue` (waiting, inflight, timeouts, rejected_full, queue_timeout_s, queue_max). `GET /health` adds a small `kv_parking` summary.

Rollback:
- Parking only: set `kvPark.hostMiB = null` (the three environment values disappear and the engine command line is the old one), keep or revert `maxContext`, then `nixos-rebuild switch`.
- Everything: `ssh root@10.1.1.12 "nixos-rebuild switch --rollback"` returns to the previous generation (816 before this change).

Checks after a switch:
```sh
systemctl is-active granite4-rtx
curl -s localhost:2701/health
curl -s localhost:2701/metrics | python3 -m json.tool | grep -A12 kv_parking
journalctl -u granite4-rtx -n 100 --no-pager | grep -E 'kvpark|self-check|reserve'
```
Expect `active`, status `ok`, `kv_parking.enabled` true, and a self-check `reserve_mib` of at least 256 (858 measured). The parity gate artifact `/var/lib/granite4-rtx/parity_gate.json` must still say `pass: true`.
