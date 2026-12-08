# Export Benchmark Report

- Generated: 2026-12-08T19:09:24.716Z
- Tag: `terminal6`
- Runtime: Node v24.19.0 (win32/x64), explicit GC: true
- Fixture: 36 materials, 48 models/nodes, 14 textures, 6 shared geometry variants (40×40 grid)

## Per-round metrics (optimized single-file GLB, one exporter instance)

| Round | GLB bytes | sha256 (first 12) | Time (ms) | RSS (MB) | Heap before (MB) | Heap after (MB) | Tex reuse | Vertex reuse | Dropped faces |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,389,848 | `b09087614440` | 23.209 | 199.73046875 | 18.2763671875 | 19.38671875 | 116 | 183 | 96 |
| 2 | 1,389,848 | `b09087614440` | 22.598 | 204.4453125 | 18.3564453125 | 19.474609375 | 116 | 183 | 96 |
| 3 | 1,389,848 | `b09087614440` | 22.452 | 208.59375 | 18.3642578125 | 19.4716796875 | 116 | 183 | 96 |
| 4 | 1,389,848 | `b09087614440` | 23.303 | 208.3828125 | 18.3583984375 | 19.47265625 | 116 | 183 | 96 |
| 5 | 1,389,848 | `b09087614440` | 23.868 | 208.64453125 | 18.3662109375 | 19.474609375 | 116 | 183 | 96 |
| 6 | 1,389,848 | `b09087614440` | 21.749 | 208.0625 | 18.3671875 | 19.4814453125 | 116 | 183 | 96 |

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

- Unique GLB hashes across 6 rounds: 1 (all bytes equal: true)
- Time min/median/p95/max/mean (ms): 21.749 / 23.209 / 23.868 / 23.868 / 22.863
- RSS MB first/last/max: 199.73046875 / 208.0625 / 208.64453125
- Heap MB first/last/max: 18.2763671875 / 18.3671875 / 18.3671875 (delta last−first: 0.0908203125)

Artifacts: `benchmarks/out/bench-scene.glb`, `bench-scene.gltf`, `bench-scene.bin`.