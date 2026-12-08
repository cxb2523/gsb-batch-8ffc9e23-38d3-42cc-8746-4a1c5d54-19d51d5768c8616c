# Export Benchmark Report

- Generated: 2026-12-08T19:18:41.051Z
- Tag: `multiround`
- Runtime: Node v24.19.0 (win32/x64), explicit GC: true
- Fixture: 36 materials, 48 models/nodes, 14 textures, 6 shared geometry variants (40×40 grid)

## Per-round metrics (optimized single-file GLB, one exporter instance)

| Round | GLB bytes | sha256 (first 12) | Time (ms) | RSS (MB) | Heap before (MB) | Heap after (MB) | Tex reuse | Vertex reuse | Dropped faces |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,389,848 | `b09087614440` | 27.139 | 207.50390625 | 17.74609375 | 18.1875 | 116 | 183 | 96 |
| 2 | 1,389,848 | `b09087614440` | 26.704 | 212.0859375 | 17.8291015625 | 18.984375 | 116 | 183 | 96 |
| 3 | 1,389,848 | `b09087614440` | 24.498 | 216.93359375 | 17.837890625 | 18.9453125 | 116 | 183 | 96 |
| 4 | 1,389,848 | `b09087614440` | 26.675 | 217.0546875 | 17.8291015625 | 18.9423828125 | 116 | 183 | 96 |
| 5 | 1,389,848 | `b09087614440` | 22.62 | 216.640625 | 17.83203125 | 33.5234375 | 116 | 183 | 96 |
| 6 | 1,389,848 | `b09087614440` | 21.564 | 217.2109375 | 17.83203125 | 33.6484375 | 116 | 183 | 96 |
| 7 | 1,389,848 | `b09087614440` | 21.758 | 217.234375 | 17.841796875 | 33.6484375 | 116 | 183 | 96 |
| 8 | 1,389,848 | `b09087614440` | 22.684 | 217.234375 | 17.8427734375 | 33.6591796875 | 116 | 183 | 96 |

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

- Unique GLB hashes across 8 rounds: 1 (all bytes equal: true)
- Time min/median/p95/max/mean (ms): 21.564 / 24.498 / 27.139 / 27.139 / 24.205
- RSS MB first/last/max: 207.50390625 / 217.234375 / 217.234375
- Heap MB first/last/max: 17.74609375 / 17.8427734375 / 17.8427734375 (delta last−first: 0.0966796875)

Artifacts: `benchmarks/out/bench-scene.glb`, `bench-scene.gltf`, `bench-scene.bin`.