# vProt v0.2 — Resident Multi-Model Serving & Virtualized GPU Memory

`vProt v0.2` brings persistent, multi-model GPU serving (`vprot serve`) and CUDA Virtual Memory Management (VMM) / Apple Silicon unified memory management to every native C++/CUDA and Metal engine in `vProt`, eliminating subprocess cold starts and CUDA Graph invalidation across variable protein sequence lengths.

---

## 1. CUDA VMM Virtualized Memory Pool (`csrc/cuda/common/vmm_arena.cuh`) & Metal Unified Arena

Protein foundation models allocate `O(L²)` pair-representation scratch buffers (`[L, L, 128]` / `[N, N, 384]`). With standard `cudaMalloc`, serving a longer protein (`L₁ → L₂`) forces `cudaFree` + `cudaMalloc`, relocating the arena base address and invalidating every previously captured CUDA Graph.

`VmmArena` (aliased as `DeviceArena` in `csrc/cuda/common/cuda_utils.cuh` for all 5 native CUDA engines) solves this using the CUDA Driver VMM API, dynamically loaded from `libcuda.so.1` via `dlopen` (zero link-time `libcuda.so` dependency, preserving static-`libcudart` `manylinux_2_28` portability):

1. **Zero-VRAM VA Reservation (`cuMemAddressReserve`)**: Reserves a contiguous `8 GiB` virtual address space (configurable via `CUDESIGN_VMM_VA_GB`) aligned to the hardware allocation granularity (2 MiB). Uses **0 bytes of physical VRAM** until mapped.
2. **Non-Relocating On-Demand Growth (`cuMemCreate` / `cuMemMap` / `cuMemSetAccess`)**: Maps physical 2 MiB-aligned chunks in 16 MiB trim-granularity steps directly at `va_base_ + mapped_bytes_`. Because `base()` never moves and existing pages `[0, old_mapped)` stay untouched, **all previously captured CUDA Graphs remain valid across arena growth**.
3. **Physical Page Reclamation (`trim_physical`)**: Synchronizes `device_id_` via an RAII device guard, unmaps and releases tail physical chunks (`cuMemUnmap` + `cuMemRelease`), returning physical VRAM directly to the GPU driver without fragmenting `cudaMalloc` or releasing the reserved VA range. Increments `mapping_epoch_` so stale graphs are never replayed.
4. **Automatic Fallback**: Falls back seamlessly to `cudaMalloc` if VMM is unavailable or disabled (`CUDESIGN_DISABLE_VMM=1`).

On **Apple Silicon (macOS Metal)**, `csrc/metal/common/metal_ctx.hpp` provides zero-copy `MTLResourceStorageModeShared` scratch arenas (`MetalArena`) backed by unified memory, reporting `recommendedMaxWorkingSetSize` and `currentAllocatedSize` to `ModelPool` and releasing scratch buffers directly on `trim`.

---

## 2. LRU CUDA Graph Pool (`csrc/cuda/common/graph_pool.cuh`)

`LruGraphPool` caches instantiated `cudaGraphExec_t` handles keyed by `(L / M / N, B, mode_flags, workspace_base, mapping_epoch)`:

- **`RF2AbEngine` & `RFdiffAbEngine`**: Switching between antibody CDR lengths (`L₁ → L₂ → L₁`, e.g., `H3:10 → H3:14 → H3:10`) grows the VMM arena in place without destroying `L₁`'s captured trunk graph; returning to `L₁` achieves **100% CUDA Graph cache hits** with zero re-capture.
- **`BoltzGenEngine`**: Caches both the 64-block Pairformer (`pf_graph_pool_`) and batched EDM diffusion step (`diff_graph_pool_`) across batch sizes (`B=1`, `B=4`, `B=16`) simultaneously.

---

## 3. Resident Native Daemons (`--serve` / `csrc/common/serve_ipc.hpp`)

All native CUDA and Apple Silicon Metal engines share a zero-dependency, newline-delimited JSON-over-stdio resident daemon protocol (sub-millisecond IPC, bounded 64 MiB line reader, recursion-depth-limited RFC-8259 JSON parser, automatic EOF cleanup):

| Resident Model ID | Native Command | Resident Ops |
|---|---|---|
| `vprot-relax` | `vprot-relax --serve` | `relax` (inline PDB or path, Amber99SB GPU) |
| `vprot-mpnn` / `vprot-solublempnn` / `vprot-abmpnn` | `vprot-mpnn serve --weights <cudw>` | `design`, `design_batch`, `multistate` |
| `vprot-boltzif` | `vprot-boltzif serve --weights <cudw>` | `ifold` (all-atom protein/ligand/NA) |
| `vprot-rf2` | `vprot-rfab serve --rf2-weights <cudw>` | `rf2` (antibody-antigen complex folding) |
| `vprot-rfantibody` | `vprot-rfab serve --rfdiff-weights ... --mpnn-weights ... --rf2-weights ...` | `design` (3-stage `AbPose→RFdiff→MPNN→RF2`), `rf2` |
| `vprot-boltzgen` | `vprot-boltzgen serve --weights <bg.cudw> [--if-weights <if.cudw>]` | `design` (batched EDM + resident BoltzIF) |
| `vprot-boltz2` | `cf-af3 --model=boltz2 --serve=<dir>` | `fold` (via `Boltz2RefoldServer`) |
| `vprot-af2` | `cf-af2 --multi --serve=<dir>` (CUDA) / Metal `_core` (macOS) | `fold` (via `vprot.design.bindcraft2`) |

Every native stdio daemon also supports control ops: `ping` (VRAM, VMM mapped MiB, graph hit/miss stats), `trim` (reclaims VMM physical pages), and `quit`.

---

## 4. VRAM LRU Manager & Length-Bucketed Continuous Batcher (`vprot/serve/`)

- **`ModelPool` (`vprot/serve/vram_manager.py`)**:
  - Enforces `--gpu-memory-utilization` (default `0.85`) or explicit `--vram-budget-mb`.
  - Lock-free around slow I/O (`start()`, `stop()`, `trim()`): uses per-slot `asyncio.Event` + monotonic `generation` counters so concurrent `release()` calls never block behind a slow model load.
  - Under VRAM pressure: Pass 1 calls `trim` on all idle resident daemons to reclaim VMM scratch pages; Pass 2 LRU-evicts the least-recently-used idle (`in_flight == 0`) daemon until headroom is met.
- **`LengthBucketedBatcher` (`vprot/serve/batcher.py`)**:
  - Snaps incoming requests to length buckets `(64, 128, 192, 256, 320, 384, 512, 640, 768, 1024, 1536, 2048)`.
  - Coalesces concurrent requests hitting `(model, op, L_bucket)` within `--batch-wait-ms` (default `15 ms`, up to `--max-batch-size` = 16) into a single batched dispatch (`design_batch` on MPNN/AbMPNN/SolubleMPNN).

---

## 5. REST / SSE API & Python SDK (`VProtClient`)

Zero third-party web framework dependencies (pure Python 3.12 `asyncio` HTTP/1.1 + Server-Sent Events):

```bash
# Launch persistent server with vprot-mpnn & vprot-relax preloaded in VRAM
vprot serve --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.85 \
  --preload vprot-mpnn,vprot-relax \
  --batch-wait-ms 15 --max-batch-size 16

# Hardened multi-user deployment with Bearer token auth & filesystem containment
vprot serve --host 0.0.0.0 --port 8000 \
  --api-key "$VPROT_API_KEY" \
  --allow-read-root /data/targets \
  --allow-write-root /data/outputs
```

### Endpoints

| Method & Route | Description |
|---|---|
| `GET /health` | Liveness, detected GPUs, VRAM budget/allocation, loaded models, batcher stats |
| `GET /v1/models` | All registered models, residency state, VRAM usage, VMM status |
| `POST /v1/models/{model}/load` | Preload a resident GPU model daemon |
| `POST /v1/models/{model}/unload` | Unload a resident model and release GPU VRAM |
| `POST /v1/models/trim` | Reclaim VMM physical scratch pages across all idle daemons |
| `POST /v1/relax` | Native CUDA Amber99SB relaxation + optional PyRosetta-free interface scoring (`score: true`) |
| `POST /v1/inverse-fold` | Single-state, coalesced-batch, or multi-state (`pdbs`) `vprot-mpnn` / `vprot-solublempnn` / `vprot-abmpnn` / `vprot-boltzif` |
| `POST /v1/fold` | Structure prediction via resident `vprot-rf2`, `vprot-boltz2`, or `vprot-af2` |
| `POST /v1/design` | Binder design via resident `vprot-rfantibody` / `vprot-boltzgen` or hub (`vprot-bindcraft2`, `vprot-germinal`, `vprot-germinal-multi`) |
| `GET /metrics` | Prometheus text metrics |
| `GET /openapi.json` | OpenAPI 3.1 schema |

Pass `"stream": true` (or `Accept: text/event-stream`) on any inference/design endpoint to stream SSE events (`started` → `result` → `done`).

All `POST` requests must send `Content-Type: application/json` (otherwise `415`), and any `POST` or `OPTIONS` request carrying an `Origin` header is checked directly (`403` for `Origin: null` or non-loopback origins unless explicitly permitted by `--cors-allow-origin`). Together these prevent arbitrary web pages from driving a local server via preflightless cross-origin requests. When bound to a loopback address, the server also requires a single valid `Host` header on HTTP/1.1 (`400` if missing or duplicated) and rejects non-loopback or malformed `Host` values (`421`) to block DNS-rebinding attacks; pass `--allowed-host NAME` (repeatable) for SSH-tunnel aliases or a local reverse proxy, and combine with `--allow-read-root` / `--allow-write-root` (opt-in so cluster `/scratch` paths work seamlessly by default) whenever restricting server-side file I/O paths.

### Python SDK (`VProtClient`)

```python
from vprot import VProtClient

with VProtClient("http://127.0.0.1:8000") as client:
    # ~15-30 ms warm inverse folding (zero cold start)
    res = client.inverse_fold(pdb_path="vhh.pdb", model="vprot-mpnn", num_seqs=8, temp=0.1)

    # Warm GPU Amber99SB relaxation + PyRosetta-free biophysics
    rel = client.relax(pdb_path="complex.pdb", score=True)

    # Streaming vprot-rfantibody design over SSE
    for event in client.design_stream(
        engine="vprot-rfantibody",
        target="rsv_site3.pdb",
        framework="h-NbBCII10.pdb",
        design_loops="H1:7,H2:6,H3:10-14",
        hotspots="T305,T456",
        num_designs=2,
    ):
        print(event["event"], event["data"])
```

---

## 6. Verified Warm Serving Benchmarks (`NVIDIA RTX PRO 6000 Blackwell`)

Measured end-to-end via `benchmarks/bench_vprot_v02_serve.py` (`v0.2.0`, post-audit). Because spawning a fresh CLI process includes ~300 ms of one-time process, CUDA context, and checkpoint-load startup overhead (not kernel compute), we report warm steady-state latencies directly and list cold subprocess time separately for startup-amortization reference only:

| Workload / Benchmark | Warm Resident `vprot serve` | Cold CLI Subprocess *(incl. startup)* | Notes |
|---|---:|---:|---|
| **`vprot-mpnn` (`B=1`, `L=127`)** | **`28.3 ms` HTTP (`15.0 ms` GPU)** | `328.0 ms` | HTTP includes `10 ms` batch-coalescing wait window |
| **`vprot-mpnn` (`B=8`, `L=127`)** | **`31.5 ms` HTTP (`18.2 ms` GPU)** | `332.1 ms` | `8×4=32` burst coalesced `8/8` (`176.6 ms` wall) |
| **`vprot-abmpnn` (`S=2, B=8`)** | **`15.0 ms` HTTP** | `321.4 ms` | Tied multi-state resident daemon |
| **`vprot-boltzif` (`1brs`, `B=8`)** | **`13.5 ms` HTTP** | `353.4 ms` | `M=1536, N=197` |
| **`vprot-relax` (`pdl1.pdb`)** | **`102.3 ms` HTTP (`93.2 ms` GPU)** | `331.9 ms` | `-6411.65 kcal/mol`, `0` violations |
| **CUDA VMM (`4 → 128 MiB` grow)** | **`0.0` replay error / `128 MiB` reclaimed** | — | Live CUDA Graph replay after in-place growth |
| **`vprot-rfantibody` (`L=369 → 373 → 369`)** | **`4,570.1 ms`** (cached replay vs `5,254.8 ms` initial capture) | — | **`15/15` RFdiff + `2/2` RF2** cross-length `LruGraphPool` hits + SSE |
| **`vprot-boltzgen` (`B=4 → B=1 → B=4`)** | **`338.5 ms`** (cached replay vs `683.4 ms` initial capture) | — | `2.02×` cached graph replay; `POST /v1/models/trim` reclaimed **`1,364 MiB`** |

### Verified Apple Silicon Metal Serving (`Apple M4 Pro`, 48 GB Unified Memory)

Measured over the identical `VProtServer` / `ModelPool` (`--gpu-memory-utilization 0.85` → `41.8 GiB` budget) and native `--serve` JSON-stdio daemons (see [docs/METAL_BACKEND.md](METAL_BACKEND.md)):

| Workload / Benchmark | Warm Resident Metal `--serve` | Cold CLI Subprocess *(incl. startup)* | Notes |
|---|---:|---:|---|
| **`vprot-mpnn` VHH (`L=364, B=1, --fast`)** | **`80.7 ms`** (min `78.6 ms`) | `143.7 ms` | Avoids per-call weight reload & MSL pipeline setup |
| **`vprot-abmpnn` (`S=2, B=4, --fast`)** | **`152.5 ms`** | — | Tied multi-state resident Metal daemon |
| **`vprot-boltzif` (`1brs`, `B=1, --fast`)** | **`36.3 ms`** (min `35.5 ms`) | `113.9 ms` | `trim` reclaimed `134.1–392.2 MiB` unified scratch |
| **`vprot-relax` (`hPDL1`, 115 aa)** | **`255.5 ms`** median (`3.91 struct/s`) | — | `0.45 MiB` GPU footprint, `0` violations |

