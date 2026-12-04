# Nix module evaluation (RAM parking)

Evaluation only: no `nixos-rebuild`, nothing under `/etc/nixos` read or written (the evaluating host is macOS and has no `/etc/nixos`). Run on branch `ram-parking` from the worktree root with nix 2.36.0 and the nixpkgs locked in `flake.lock`.

`docs/ram-parking-results/nix-eval.nix` builds throwaway `nixosSystem` values (x86_64-linux) that import `nixosModules.granite4Rtx`. `pkgs.hello` stands in for the api and engine packages, since the real ones are CUDA builds and are not needed to evaluate the unit. It prints `systemd.services.granite4-rtx.environment` (PATH removed below), `LimitMEMLOCK`, and the messages of failed assertions.

```
nix eval --impure --json --expr 'import ./docs/ram-parking-results/nix-eval.nix { flakeDir = toString ./. ; }' | jq -S 'map_values(.environment |= del(.PATH))'
```

```json
{
  "defaultsScaffold": {
    "LimitMEMLOCK": null,
    "environment": {},
    "failedAssertions": []
  },
  "defaultsServing": {
    "LimitMEMLOCK": "infinity",
    "environment": {
      "G4_KV8": "0",
      "GRANITE4_GATE": "/var/lib/granite4-rtx/parity_gate.json",
      "GRANITE4_MAX_CONTEXT": "8192",
      "GRANITE4_SESSIONS": "1"
    },
    "failedAssertions": []
  },
  "deploy": {
    "LimitMEMLOCK": "infinity",
    "environment": {
      "G4_DRAFT_KV": "4",
      "G4_KV8": "5",
      "GRANITE4_EAGLE_HEAD": "/opt/granite4-rtx-4070-ti-super/eagle/heads/r12.safetensors",
      "GRANITE4_EAGLE_K": "4",
      "GRANITE4_GATE": "/var/lib/granite4-rtx/parity_gate.json",
      "GRANITE4_KV_PARK_MIB": "12432",
      "GRANITE4_KV_POOL_TOKENS": "131072",
      "GRANITE4_MAX_CONTEXT": "131072",
      "GRANITE4_QUEUE_MAX": "32",
      "GRANITE4_QUEUE_TIMEOUT_S": "900",
      "GRANITE4_SESSIONS": "2"
    },
    "failedAssertions": []
  },
  "live816": {
    "LimitMEMLOCK": "infinity",
    "environment": {
      "G4_DRAFT_KV": "4",
      "G4_KV8": "5",
      "GRANITE4_EAGLE_HEAD": "/h.safetensors",
      "GRANITE4_EAGLE_K": "4",
      "GRANITE4_GATE": "/var/lib/granite4-rtx/parity_gate.json",
      "GRANITE4_KV_POOL_TOKENS": "131072",
      "GRANITE4_MAX_CONTEXT": "65536",
      "GRANITE4_SESSIONS": "2"
    },
    "failedAssertions": []
  },
  "parkNoCheckpoint": {
    "LimitMEMLOCK": null,
    "environment": {},
    "failedAssertions": [
      "services.granite4-rtx.kvPark.hostMiB needs services.granite4-rtx.checkpoint (RAM parking is a GPU engine feature)"
    ]
  },
  "poolTooSmall": {
    "LimitMEMLOCK": "infinity",
    "environment": {
      "G4_KV8": "0",
      "GRANITE4_GATE": "/var/lib/granite4-rtx/parity_gate.json",
      "GRANITE4_KV_POOL_TOKENS": "65536",
      "GRANITE4_MAX_CONTEXT": "131072",
      "GRANITE4_SESSIONS": "1"
    },
    "failedAssertions": [
      "services.granite4-rtx.kvPoolTokens must be >= services.granite4-rtx.maxContext (one session must fit the pool)"
    ]
  }
}
```

## Reading the output

- `deploy` (checkpoint, kv5, sessions 2, maxContext 131072, kvPoolTokens 131072, eagle k 4 and draftKv 4 as in generation 816, kvPark 12432 / 900 / 32): no failed assertions. The environment has `GRANITE4_KV_PARK_MIB=12432`, `GRANITE4_QUEUE_TIMEOUT_S=900`, `GRANITE4_QUEUE_MAX=32`, `GRANITE4_MAX_CONTEXT=131072`, `GRANITE4_SESSIONS=2`, `GRANITE4_KV_POOL_TOKENS=131072`, `G4_KV8=5`, `G4_DRAFT_KV=4`, `GRANITE4_EAGLE_K=4`, and `LimitMEMLOCK` is `infinity`. This matches docs/ram-parking.md and docs/deployment.md. The eagle head path is a placeholder; the live path was not read.
- `defaultsServing` and `defaultsScaffold` (no kvPoolTokens, no kvPark): no failed assertions and no `GRANITE4_KV_POOL_TOKENS`, `GRANITE4_KV_PARK_MIB` or queue variables. The `kvPoolTokens >= maxContext` assertion is skipped when `kvPoolTokens` is null.
- `live816` (maxContext 65536, kvPoolTokens 131072, parking off): no failed assertions and no parking variables.
- `poolTooSmall` (kvPoolTokens 65536 < maxContext 131072) fails the new assertion. `parkNoCheckpoint` (hostMiB without checkpoint) fails the kvPark assertion.

The output agrees with the docs, so neither the module nor the docs were changed.

Not covered: building the real packages, the engine command line (`--kv-park-mib`, `--queue-control`, added by the frontend from `GRANITE4_KV_PARK_MIB` and checked in tests/test_queue_control.py), and starting the unit on gremlin-1.
