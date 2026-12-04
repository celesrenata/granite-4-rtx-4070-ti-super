# Park / restore latency per event (measured)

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
