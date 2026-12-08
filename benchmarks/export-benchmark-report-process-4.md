# Export Benchmark Report

- Generated: 2026-12-08T19:18:45.124Z
- Tag: `process-4`
- Runtime: Node v24.19.0 (win32/x64), explicit GC: true
- Fixture: 36 materials, 48 models/nodes, 14 textures, 6 shared geometry variants (40×40 grid)

## Per-round metrics (optimized single-file GLB, one exporter instance)

| Round | GLB bytes | sha256 (first 12) | Time (ms) | RSS (MB) | Heap before (MB) | Heap after (MB) | Tex reuse | Vertex reuse | Dropped faces |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,389,848 | `b09087614440` | 28.152 | 209.52734375 | 17.748046875 | 18.197265625 | 116 | 183 | 96 |

## Dedup vs naive per-write baseline

| Export path | Bytes | Images/accessors |
|---|---:|---:|
| Naive GLB (`deduplicate:false`) | 21,828,480 | 124 images / 192 accessors |
| Optimized GLB (this run) | 1,389,848 | 8 images / 9 accessors |
| Separated glTF JSON | 39,301 | — |
| Separated scene.bin | 1,350,536 | — |

**Byte reduction: 20,438,632 bytes (93.63% smaller, 15.71× less).**

## Reuse counts (per round, identical every round)

- Texture role references: 126
- Distinct texture entries referenced: 14; distinct pixel images written: 8
- Texture reference reuses (same scene texture → one glTF texture): 112
- Texture content reuses (byte-identical entries share pixels): 4
- Missing-pixel (CORS) references preserved with metadata: 2
- Texture payload bytes requested (naive accounting): 18,239,296; written: 1,176,666
- Vertex/attribute requests: 192; payloads written: 9; accessor reuse hits: 183
- Geometry bytes requested: 3,503,616; written: 173,852
- Out-of-range index faces dropped: 96 (288 bad index values)

## Stability / memory

- Unique GLB hashes across 1 rounds: 1 (all bytes equal: true)
- Time min/median/p95/max/mean (ms): 28.152 / 28.152 / 28.152 / 28.152 / 28.152
- RSS MB first/last/max: 209.52734375 / 209.52734375 / 209.52734375
- Heap MB first/last/max: 17.748046875 / 17.748046875 / 17.748046875 (delta last−first: 0)

Artifacts: `benchmarks/out/bench-scene.glb`, `bench-scene.gltf`, `bench-scene.bin`.