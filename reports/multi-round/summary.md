# Multi-round probe summary (task A1–A7)

- Generated: 2026-12-08T21:03:41.272Z
- Node: v24.19.0 · platform: win32 · git: 97fb618
- Independent CLI probe processes: 3
- Workload per process: 8 edit rounds × 240 move events @ 128px + 300-cycle marathon

## Cross-process gates

| Gate | Budget | Observed | Result |
| --- | --- | --- | --- |
| Last/first round composite time ratio (worst process) | ≤ 1.30 | 1.019 | PASS |
| Marathon last/first composite ratio (worst) | ≤ 1.30 | 1.129 | PASS |
| All round hashes identical within every process | yes | true | PASS |
| Same final hash across all processes | yes | 442f7c19 | PASS |
| Screen/export parity clean everywhere | zero diffs | true | PASS |
| Every process report's built-in checks | all true | 3/3 | PASS |

## Per-process metrics

| Report | Round time ratio | Marathon ratio | Round hash | History bytes/round (unique) | Hist slope B/round | Heap slope B/round | Marathon hist max | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stress-cli-1.json | 0.986 | 1.129 | 442f7c19 | 896KiB/896KiB/896KiB/896KiB/896KiB/896KiB/896KiB/896KiB | 0 | 14546 | 2.50MiB | ✅ |
| stress-cli-2.json | 0.958 | 1.073 | 442f7c19 | 896KiB/896KiB/896KiB/896KiB/896KiB/896KiB/896KiB/896KiB | 0 | 14521 | 2.50MiB | ✅ |
| stress-cli-3.json | 1.019 | 0.920 | 442f7c19 | 896KiB/896KiB/896KiB/896KiB/896KiB/896KiB/896KiB/896KiB | 0 | 14368 | 2.50MiB | ✅ |

The `node --test` repetition logs (`parity-*.log`, `stress-test-*.log`) in this directory
contain the A1–A3 pixel assertions and the in-process 5-round stress gates.
