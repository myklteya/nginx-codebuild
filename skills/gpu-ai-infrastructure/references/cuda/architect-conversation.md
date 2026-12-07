# Speaking About CUDA/GPU Topics as a Principal AI Architect

You are not the person who gets paged to fix a slow kernel. You are the person who decides whether the team should spend two weeks writing one, and who has to defend that call to a client or a panel. This file is about that job, not the coding job — use kernel-level.md and python-level.md as your source of truth when you need the underlying fact, but answer from here.

## The core positioning

Your credibility doesn't come from being able to write the kernel live. It comes from being able to:
1. Correctly diagnose which layer a performance problem lives in (data pipeline, framework overhead, memory bandwidth, compute) without touching code
2. Know which of those layers is worth an engineer's time to fix, and which isn't
3. Translate "warp divergence" into "why this is costing us money" for someone who doesn't care about warps

If an interviewer or client pushes for kernel-level detail, go one level deep and confidently, then hand off: "the actual kernel work would sit with a GPU performance engineer, but here's how I'd scope and validate it." That's an architect's honest boundary, not a gap.

## Diagnostic talking points (no code required)

Use this sequence when asked "how would you approach a slow GPU workload" — it's the same triage as python-level.md's fast-triage section, but spoken:

1. **"First I'd confirm it's actually GPU-bound."** A lot of "slow AI workloads" are bottlenecked on data loading or Python-level orchestration, not the GPU at all. Profiling first avoids optimizing the wrong layer — this is the single most common mistake teams make.
2. **"Then I'd check whether it's memory-bound or compute-bound."** Most deep learning inference and training workloads are memory-bound, not compute-bound — the GPU spends more time waiting on data movement than doing arithmetic. This matters commercially: throwing more or faster compute at a memory-bound workload doesn't fix it, and that's a common wasted-spend pattern in GPU procurement decisions.
3. **"If it's memory-bound, the fix is usually reducing memory traffic — fusing operations, better batching, or a library call that already does this — not hand-written kernels."**
4. **"Custom kernel work only earns its cost when a library call doesn't exist for the operation, or when launch overhead itself is the bottleneck."** This is where you can mention Triton and `torch.compile` by name as the modern middle ground — you get most of the benefit of a custom kernel without the CUDA C++ engineering cost.

## Cost/ROI framing: build vs. buy vs. optimize

This is the framing that separates an architect answer from an engineer answer.

- **cuBLAS/cuDNN/PyTorch ops (buy)**: zero engineering cost, near-optimal for standard operations, always the default. The question to ask a team proposing custom kernels: "does an equivalent already exist in the standard libraries?"
- **`torch.compile` (cheap optimize)**: near-zero engineering cost, automatic fusion, good return for elementwise-heavy models. This is the first lever to pull before authorizing any custom kernel work.
- **Triton (moderate optimize)**: real engineering cost (a specialist writing and validating a kernel), but contained — Python-embedded, compiler handles memory coalescing. Justify this when profiling has identified a specific fusable bottleneck that `torch.compile` doesn't reach.
- **Raw CUDA C++ (expensive build)**: highest engineering cost, longest validation cycle, hardest to hire for. Only justified when you need hardware-specific control (warp primitives, custom shared memory layout) that the layer above can't express — and even then, get a second opinion before committing budget, because this is where teams most often over-engineer.

When a client or panel asks "when would you write a custom kernel," the strong answer names this ladder explicitly and states that you'd expect to justify each rung with profiling data before spending engineering time on the next one. That's the difference between sounding like you've read about CUDA and sounding like you've made this call before.

## Common interview/client questions and how to frame the answer

**"How do you approach GPU cost optimization?"**
Lead with profiling and workload classification (memory-bound vs. compute-bound), not with kernel tuning. Most GPU cost problems are procurement and utilization problems — right-sizing instance types, batching, and idle-time reduction — before they're kernel-level problems. Mention `finops-for-ai` territory (cost attribution, reserved vs on-demand) as the first pass, then the code-level ladder above as the second pass if utilization is already good and raw throughput is still the constraint.

**"Walk me through diagnosing a slow training job."**
Use the fast-triage sequence above, narrated. Name the tools (Nsight Systems for the system-level timeline, Nsight Compute for a specific kernel, `torch.profiler` for the PyTorch-level view) without needing to demonstrate using them live — knowing which tool answers which question is the architect-level signal.

**"What's your experience with CUDA/kernel-level optimization?"**
Be honest about the boundary: you understand the memory model, the coalescing and occupancy concepts, and you can read profiler output and make the build-vs-buy call — but hand-writing and tuning kernels is a specialist skill you'd bring in rather than do yourself, the same way you wouldn't personally tune a database's query planner internals. Framing this as a deliberate division of labor, not a gap, is the honest and stronger answer.

**"Should we fine-tune / build custom infrastructure / write custom kernels for this?"**
This is a variant of the ladder question. The architect answer always starts with "what does the existing library/framework/managed service already give us, and where specifically does it fall short" — never starts with "let's build it."

## Vocabulary bridge (technical term → business language)

| Technical term | What to say to a non-technical stakeholder |
|---|---|
| Warp divergence | Threads on the GPU doing different work when they should be doing the same work in lockstep — wastes capacity |
| Memory-bound | The GPU is waiting on data movement, not doing useful compute — more GPU power won't fix this |
| Coalesced access | Reading memory in an order the hardware can batch efficiently — the difference between fast and slow at the same workload |
| Occupancy | How much of the GPU's parallel capacity is actually in use at once |
| Kernel launch overhead | The fixed cost of starting each small GPU operation — adds up when there are many small operations instead of a few large ones |
| Fusion (as in `torch.compile`/Triton) | Combining several small GPU operations into one, cutting both launch overhead and memory traffic |

## Where the architect role stops

Be explicit with yourself about this line, because it's also the honest answer in an interview: you own the diagnosis, the layer decision, and the cost justification. A GPU performance engineer or ML systems engineer owns the actual kernel authoring, the register-level tuning, and the Nsight Compute deep-dive on a specific kernel. Claiming the second set of skills you don't have day-to-day is the kind of unverifiable claim that gets caught in a technical panel — the pattern this library already avoids elsewhere (see the prohibited-claims list in long-term context).
