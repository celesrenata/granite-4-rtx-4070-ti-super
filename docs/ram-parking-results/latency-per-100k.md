# Park / restore latency per 100K-position session (K5:V4 + EAGLE draft KV)

All values below are **measured** on gremlin-1 (RTX 4070 Ti SUPER, PCIe Gen 4 x8) with the worktree engine, `--max-context 131072 --kv-pool-tokens 131072 --kv-park-mib 12432 --queue-control`, EAGLE k=4, K5:V4, in GPU window 3 (2026-12-04 07:22-07:32Z) and window 4 (07:45-07:49Z). Raw lines: `e2e/P.engine.err`, `e2e/M.engine.err`.

| quantity | value | file |
| --- | --- | --- |
| page record (main + draft) | 3,182,592 B (3,108 KiB), 64 positions | pcie-bench.jsonl |
| 100K positions | 1,563 pages x 3,182,592 B = 4,974,391,296 B (arithmetic) | |
| park (D2H), 1,563-page equivalent | 394 ms (phase P, scaled linearly from 7 events, 12.62 GB/s) | e2e/P.json, e2e/latency-per-100k.md |
| restore (H2D), 1,563-page equivalent | 425 ms (phase P, scaled linearly from 5 events, 11.70 GB/s) | e2e/P.json |
| microbenchmark, 1,563 pages | park 395.5 ms, restore 425.3 ms | pcie-bench-window2.jsonl |
| largest single event (phase P) | park 1,461 pages (93,504 positions) 368.0 ms; restore 1,444 pages (92,416 positions) 392.9 ms | e2e/P.json |
| host store alloc (12,432 MiB, 4,096 records, 64 chunks) | 2,817 ms (phase P), 2,879 ms (phase M) | e2e/P.engine.err, e2e/M.engine.err |
| selfcheck reserve_mib at maxContext 131072 (131,056-token prefill, 2 sessions, EAGLE) | 858 MiB (>= 256 required); 858 MiB also with the default 2,049-token self-check | e2e/M.json, e2e/P.engine.err |
| nvidia-smi used / total after ready (phase M) | 15,137 / 16,376 MiB | e2e/M.json |
| engine RSS / VSZ (phase M, parking on) | 22,781,548 KiB / 47,021,568 KiB | e2e/M.json |
| full swap (park one + restore other) per turn | 0.71-0.76 s, sum of the park and restore events of one turn in phase P (e.g. 343.9 + 370.2, 368.0 + 392.9 ms; main + draft) | e2e/P.json |

Phase P turn times (client side, `e2e/P.json`): A1 68.3 s and B1 91.5 s (100K / 118K prefill), resumed turns 3.7-4.3 s (reference, parking off: 3.0-3.6 s), simultaneous final pair A4 7.75 s and B4 3.65 s with A4 queued 4,380 ms in the engine (`pair_queue_ms`), B4 12.7 ms.


Source: `e2e/P.json` (phase P, 131,072-position pool, K5:V4 + EAGLE draft KV) and `e2e/S1.json`; raw kvpark log lines in `e2e/*.engine.err`.

| phase | event | session | pages | positions | bytes | ms | GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P | park | 0 | 1362 | 87168 | 4334690304 | 343.9 | 12.61 |
| P | park | 1 | 1378 | 88192 | 4385611776 | 347.1 | 12.63 |
| P | restore | 0 | 1362 | 87168 | 4334690304 | 370.2 | 11.71 |
| P | park | 0 | 1395 | 89280 | 4439715840 | 352.4 | 12.6 |
| P | restore | 1 | 1378 | 88192 | 4385611776 | 374.8 | 11.7 |
| P | park | 1 | 1412 | 90368 | 4493819904 | 356.0 | 12.62 |
| P | restore | 0 | 1395 | 89280 | 4439715840 | 379.4 | 11.7 |
| P | park | 0 | 1428 | 91392 | 4544741376 | 360.3 | 12.61 |
| P | restore | 1 | 1412 | 90368 | 4493819904 | 384.0 | 11.7 |
| P | park | 0 | 16 | 1024 | 50921472 | 4.1 | 12.44 |
| P | park | 1 | 1461 | 93504 | 4649766912 | 368.0 | 12.64 |
| P | restore | 0 | 1444 | 92416 | 4595662848 | 392.9 | 11.7 |

Phase P park: 7 events, 8452 pages, 26899267584 bytes, 2131.8 ms in total, 12.62 GB/s average, 394 ms per 1,563 pages (100K positions, scaled linearly from this phase's events).

Phase P restore: 5 events, 6991 pages, 22249500672 bytes, 1901.3 ms in total, 11.70 GB/s average, 425 ms per 1,563 pages (100K positions, scaled linearly from this phase's events).
