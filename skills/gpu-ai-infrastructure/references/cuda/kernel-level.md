# CUDA Kernel-Level Reference

## Thread hierarchy

- **Thread** — smallest execution unit, runs one instance of the kernel.
- **Warp** — 32 threads, the actual unit the hardware schedules and executes in lockstep (SIMT). Divergent branches within a warp serialize — both paths execute, with threads masked off on the path they didn't take. Divergence is a real cost, not a style issue.
- **Block** — a group of threads (up to 1024 on current architectures) that can synchronize via `__syncthreads()` and share data through shared memory. A block runs on a single SM (streaming multiprocessor) and stays there for its lifetime.
- **Grid** — all blocks launched for a kernel call. Blocks in a grid cannot synchronize with each other directly (short of grid-wide sync primitives on newer architectures) — assume block execution order is unspecified.

Launch syntax:
```cpp
kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args);
```
`gridDim` and `blockDim` can be 1D, 2D, or 3D (`dim3`). Thread/block indices inside the kernel: `threadIdx`, `blockIdx`, `blockDim`, `gridDim`.

Common global index pattern (1D):
```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx < n) { /* work */ }
```
The bounds check matters — grid size is usually rounded up to a multiple of block size, so the last block can have out-of-range threads.

## Memory hierarchy

| Memory type | Scope | Speed | Notes |
|---|---|---|---|
| Registers | Per-thread | Fastest | Spills to local memory (slow) if you use too many — check with `--ptxas-options=-v` |
| Shared memory | Per-block | ~100x faster than global | Manually managed, on-chip, split into banks (see below) |
| Local memory | Per-thread | Slow (lives in global memory) | Used for register spills and large per-thread arrays |
| Global memory | Whole grid | Slow (hundreds of cycles latency) | Main GPU memory (VRAM), coalescing is critical |
| Constant memory | Whole grid, read-only | Fast if all threads in a warp read the same address (broadcast) | 64KB limit, cached |
| Texture memory | Whole grid, read-only | Fast for spatially local access patterns | Mostly legacy for compute workloads; still relevant for image/vision kernels |

### Coalesced access

When threads in a warp access global memory, the hardware tries to combine those accesses into as few memory transactions as possible. This works best when consecutive threads access consecutive addresses (e.g., `data[idx]` where `idx` is the standard global thread index). Strided or scattered access (`data[idx * stride]` with large stride, or random indices) forces separate transactions per thread — this is the most common cause of a kernel being far slower than the theoretical memory bandwidth suggests.

Practical check: if you're indexing a 2D array, make sure the innermost (fastest-varying) thread index maps to the innermost (contiguous) memory dimension. Row-major storage means threads should vary across columns, not rows.

### Shared memory bank conflicts

Shared memory is divided into 32 banks (matching warp size). If multiple threads in a warp access different addresses in the same bank simultaneously, those accesses serialize (a bank conflict). Same address in the same bank is fine (broadcast). A common trigger: a `[32][32]` shared memory tile where threads access `tile[threadIdx.x][k]` — striding by 32 floats lands every thread in the same bank. Fix: pad the tile to `[32][33]` to break the stride alignment.

## Streams and async execution

Streams let you overlap kernel execution with memory transfers (and with other kernels, if the GPU has capacity). Default stream (`0`) is (mostly) synchronous with everything else unless you use `cudaStreamNonBlocking`.

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);
cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);
kernel<<<grid, block, 0, stream>>>(args);
cudaStreamSynchronize(stream);
```

Overlap pattern: split work into chunks, use multiple streams so chunk N's kernel runs while chunk N+1's data transfers — hides transfer latency behind compute. Requires pinned (page-locked) host memory (`cudaMallocHost`) for the async copy to actually be async; pageable memory forces a sync copy under the hood.

## Occupancy

Occupancy = active warps per SM ÷ maximum possible warps per SM. Higher occupancy gives the scheduler more warps to hide memory latency with — when one warp stalls on a memory fetch, another can run. It is not a direct proxy for performance; a kernel can run well below 100% occupancy and still be fast if it's compute-bound with enough warps to hide latency.

Occupancy is limited by whichever resource runs out first:
- **Registers per thread** × threads per block, vs. registers per SM
- **Shared memory per block**, vs. shared memory per SM
- **Threads per block**, vs. max threads per SM (block scheduling granularity)

Use `cudaOccupancyMaxActiveBlocksPerMultiprocessor()` or Nsight Compute's occupancy view rather than hand-calculating — the register/shared memory limits vary by compute capability and get this wrong easily by hand.

## Kernel patterns worth knowing cold

**Reduction (sum/max/etc. across an array)**: naive version has every thread write to one location (serialized). Standard pattern is a tree reduction within shared memory per block, then a second kernel (or atomic) to combine block results. Warp-level primitives (`__shfl_down_sync`) avoid shared memory entirely for the final warp of the reduction and are meaningfully faster on modern architectures.

**Tiled matrix multiply**: naive version reads each element of A and B from global memory once per output element it contributes to — massive redundant global memory traffic. Tiled version loads a tile of A and B into shared memory, has all threads in the block reuse that tile, then slides to the next tile. This is the core idea behind why library GEMM (cuBLAS) is so much faster than a naive loop — it's mostly memory traffic reduction, not cleverer arithmetic.

**Transpose**: naive global-to-global transpose has coalesced reads but uncoalesced writes (or vice versa) — you can't have both directly. Standard fix: stage through a shared memory tile (padded to avoid bank conflicts, see above), which lets both the read and write be coalesced.

## Integration with cuBLAS / cuDNN

Don't hand-write GEMM, convolution, or standard normalization kernels — cuBLAS and cuDNN are tuned per architecture (tensor core usage, tiling, kernel selection heuristics) and a hand-written version starts from behind. Reach for a custom kernel only for operations the libraries don't cover (fused custom activation + elementwise ops, unusual sparsity patterns, or gluing several ops together to avoid intermediate memory round-trips — the same motivation behind Triton's existence, see `python-level.md`).
