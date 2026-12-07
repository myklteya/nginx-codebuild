# Python-Level CUDA Reference

## PyTorch CUDA internals

- **Device placement**: `.to('cuda')` / `.cuda()` triggers an async copy from the caller's perspective — the CPU call returns before the transfer completes, unless you're copying from pageable memory or the destination requires immediate sync. Don't assume a tensor is on-device just because the call returned; add `torch.cuda.synchronize()` when timing manually.
- **Stream semantics**: PyTorch has a default stream per device. Operations queue onto it and execute in order relative to each other, but are async relative to the CPU. Use `torch.cuda.Stream()` and `with torch.cuda.stream(s):` for manual overlap (e.g., overlapping data loading with compute) — same idea as CUDA C++ streams, wrapped.
- **CUDA graphs**: `torch.cuda.CUDAGraph` captures a sequence of kernel launches and replays them with near-zero CPU launch overhead. Worth it when kernel launch overhead (not kernel execution time) is the bottleneck — common in small-batch inference with many small ops. Requires static shapes and no data-dependent control flow inside the captured region.
- **Mixed precision**: `torch.autocast` picks FP16/BF16 for ops that tolerate it and keeps FP32 where numerically necessary (reductions, loss computation). BF16 has the same exponent range as FP32 (no separate loss scaling needed) at lower mantissa precision; FP16 needs `GradScaler` to avoid gradient underflow. Choice depends on hardware — check what your GPU generation supports natively before assuming BF16 is free.

## `torch.compile`

Traces the model, fuses eligible operations (mainly elementwise chains) into fewer kernel launches via TorchInductor, and can generate Triton kernels automatically for the fused regions. Where it helps most: models with many small elementwise ops where Python/launch overhead dominates over actual compute (typical in custom activation functions, normalization layers, or anything with a long chain of `.add()`, `.mul()`, `.relu()` etc.).

Where it doesn't help: models already dominated by large GEMM/conv calls into cuBLAS/cuDNN — those are already near-optimal, fusion around them has little left to gain. Data-dependent control flow (`if tensor.item() > 0:`) causes graph breaks, which reintroduce Python overhead at that point — check `torch._dynamo.explain()` output for graph break locations before assuming compile "isn't working."

## Triton kernel authoring

Triton is a Python-embedded language that compiles to PTX (like CUDA C++) but handles memory coalescing and some scheduling decisions automatically — you write in terms of blocks of data, not individual threads.

Minimal structure:
```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)
```
Key differences from raw CUDA: `tl.load`/`tl.store` with a `mask` replace manual bounds checks; `BLOCK_SIZE` is chosen per-kernel and often autotuned (`triton.autotune` over multiple `BLOCK_SIZE`/`num_warps` combinations) rather than hand-picked. You still need to think about memory access patterns (Triton doesn't rescue you from a fundamentally strided access pattern) but you don't manage shared memory tiling by hand for common cases — the compiler does it.

When to reach for Triton over `torch.compile`'s auto-fusion: when you need a specific fused operation `torch.compile` won't discover on its own (e.g., a custom attention variant, a fused optimizer step), or when you want explicit control over block size and autotuning for a known-hot kernel.

## Profiling

### `torch.profiler`
```python
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True, profile_memory=True) as prof:
    model(input)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
```
Gives per-op CUDA time, CPU time, and memory. First thing to check: is CPU time or CUDA time dominating the timeline? If CPU time (Python overhead, data loading) dominates, kernel optimization won't move the needle — fix the CPU-side bottleneck first. Export a Chrome trace (`prof.export_chrome_trace()`) and view in `chrome://tracing` or Perfetto for a visual timeline showing actual overlap (or lack of it) between CPU and GPU work.

### Nsight Systems (`nsys`)
System-level timeline: CPU threads, CUDA streams, memory copies, kernel launches, NVTX ranges if you've annotated your code. Use this first to answer "where does the time actually go" across the whole pipeline (data loading, host-to-device copy, compute, host sync) before drilling into a single kernel.
```bash
nsys profile -o output python train.py
nsys stats output.nsys-rep
```

### Nsight Compute (`ncu`)
Kernel-level deep dive: occupancy, memory throughput vs. theoretical peak, warp stall reasons, register/shared memory usage per kernel. Use this once Nsight Systems has told you which specific kernel is worth optimizing — running `ncu` on every kernel in a large model is slow and mostly noise.
```bash
ncu --set full -o report python train.py
```
The "warp stall reasons" breakdown is usually the fastest way to diagnose why a specific kernel is slow: memory dependency stalls point to coalescing or bandwidth issues, execution dependency stalls point to insufficient instruction-level parallelism, and long scoreboard stalls typically point to global memory latency not being hidden by enough active warps (occupancy).

## Memory debugging

### OOM (out of memory)
`torch.cuda.OutOfMemoryError` doesn't necessarily mean you need more GPU memory — check `torch.cuda.memory_summary()` first. Common causes beyond "model genuinely too big":
- **Fragmentation**: repeated alloc/free of varying-size tensors (common with variable-length sequences or dynamic batch sizes) can fragment the CUDA caching allocator's memory pool even when total free memory looks sufficient. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (or `max_split_size_mb` tuning) can help.
- **Retained computation graph**: holding a reference to a tensor that still has `.grad_fn` set (e.g., appending loss values to a list without `.item()` or `.detach()`) keeps the entire backward graph alive. This is the single most common "memory leak" in training loops that aren't actually leaking, just accumulating graphs.
- **Activation memory in training**: scales with batch size × sequence length × model depth. Gradient checkpointing (`torch.utils.checkpoint`) trades recompute for memory by not storing intermediate activations — check whether the workload is compute-bound enough to afford this before applying it.

### Leaks
`torch.cuda.memory_allocated()` measured across iterations, not once — if it climbs steadily and doesn't plateau after a few steps, something is being retained that shouldn't be. Usual suspects: metrics/logging code holding tensor references instead of detached scalars, hooks registered but never removed, or a cache (e.g., a KV cache in a custom inference loop) growing without bound.

### Synchronization bugs
CUDA errors often surface on a kernel launch that's unrelated to the actual bug, because errors from async kernel execution can be reported late. Set `CUDA_LAUNCH_BLOCKING=1` to force synchronous execution during debugging — this makes the error surface at the actual offending kernel launch, at the cost of losing all async overlap (don't leave this set in production runs).
