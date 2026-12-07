
# CUDA Programming Reference

Hands-on reference for writing and debugging CUDA at two levels: raw kernel code and the Python/framework layer sitting on top of it. This is a working reference, not a tutorial — use it to look up patterns, diagnose problems, and check yourself before writing GPU code.

## Three entry points

**references/kernel-level.md** — CUDA C++: thread hierarchy, memory types, kernel launch mechanics, streams and async execution, common kernel patterns (reduction, tiling, transpose), integration with cuBLAS/cuDNN.

**references/python-level.md** — PyTorch CUDA internals, `torch.compile`, Triton kernel authoring, `torch.profiler` and Nsight workflows, memory debugging (OOM, fragmentation, leaks).

**references/architect-conversation.md** — how to discuss GPU/CUDA-level topics as a Principal AI Architect: interview and client-facing framing, cost/ROI language for the build-vs-buy-vs-optimize decision, diagnostic talking points without live code, and where the architect's job stops and a GPU performance engineer's starts.

Read the relevant file before answering — don't answer CUDA-level questions from general knowledge alone, the memory model and occupancy math need to be exact.

## Which entry point to use

Default to **architect-conversation.md** unless the request clearly needs code (Michael is writing/debugging a kernel himself, e.g. the trading agent or a hands-on build). Signals for architect mode: interview prep, client or panel conversation, presales, "how would I explain/answer/position this," or any context where the deliverable is spoken or written prose rather than code. Signals for hands-on mode: a specific kernel, profiler output, or error message pasted in, or an explicit ask to write/fix code. When ambiguous, lead with the architect framing and offer to go deeper into code if useful — that matches how the conversation will actually go in an interview or client setting.

## Decision: which layer to write in

Work top-down. Don't drop a layer until the one above it demonstrably can't do the job.

1. **Library call** (cuBLAS, cuDNN, or a PyTorch op) — if an equivalent exists, use it. NVIDIA's library kernels are hand-tuned per architecture; a bespoke kernel starts behind and has to earn the right to exist.
2. **`torch.compile`** — if the bottleneck is Python overhead or op fusion, this usually closes the gap without hand-written kernels. Check `references/python-level.md` for what it can and can't fuse.
3. **Triton** — if you need a custom kernel (fused op, unusual memory pattern, activation function library doesn't have) but want to stay in Python and let the compiler handle register allocation and memory coalescing.
4. **Raw CUDA C++** — only when you need control Triton doesn't expose: warp-level primitives, custom shared memory layouts the Triton scheduler won't produce, or integration with an existing C++ codebase.

State which layer you're recommending and why before writing code — don't default to raw CUDA because it's the "real" answer.

## Verification discipline

CUDA has version-sensitive behavior (unified memory semantics, cooperative groups, async memcpy) that changed across CUDA toolkit versions. If Michael names a specific CUDA/PyTorch/Triton version, or the answer depends on hardware generation (Ampere vs Hopper vs Blackwell — e.g., TMA, thread block clusters, FP8 support are Hopper+), flag the version dependency explicitly rather than giving a version-agnostic answer that might be wrong for his stack. Do not invent specific benchmark numbers, occupancy percentages, or throughput figures — compute them from the formulas in the reference files or say they need profiling to confirm.

## Fast triage for "my GPU code is slow"

Ask in this order, don't skip steps:

1. **Is it actually GPU-bound?** Profile first (`references/python-level.md` → profiling section). A slow "GPU" workload that's actually CPU-bound on data loading or Python overhead will not be fixed by kernel tuning.
2. **Memory-bound or compute-bound?** Check arithmetic intensity (FLOPs per byte moved). Most deep learning ops are memory-bound — the fix is reducing memory traffic (fusion, better access patterns), not more FLOPs.
3. **If memory-bound: is access coalesced?** Uncoalesced global memory access is the single most common cause of a 5-10x slowdown in hand-written kernels. Check `references/kernel-level.md` → memory hierarchy.
4. **If compute-bound: what's occupancy?** Low occupancy from register pressure or shared memory over-allocation stalls the SM. Check the occupancy section before assuming you need a faster algorithm.
5. **Only then** consider algorithmic changes or a different kernel design.

## What this skill does not cover

- GPU cluster sizing, interconnect selection, multi-node topology — that's `nvidia-gpu-architect`
- NIM/NeMo/Triton Inference Server deployment — that's `nvidia-rag-architect`
- Model architecture or training hyperparameters — not a GPU programming concern
