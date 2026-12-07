---
name: "gpu-ai-infrastructure"
description: "GPU and AI infrastructure: cluster design, on-prem/sovereign deployment, CUDA performance, NVIDIA stack, multi-vendor comparison. Covers GPU cluster sizing, AISim simulated inference sizing (GPU count for a request rate and latency SLA), DGX/HGX, NVLink, InfiniBand, RDMA/RoCE, GPUDirect Storage, AI storage, VAST Data, Slurm, Kubernetes GPU Operator, gang scheduling, SuperPOD, BOM/POC scoping. Also on-prem, air-gapped, sovereign AI: bare metal LLMs, vLLM, Triton, open-weight models, defence positioning. Also NIM fit checks and POC validation (deploy, smoke test, AIPerf benchmark, tune), NVIDIA RAG Blueprint, NeMo Retriever, Milvus. Also CUDA performance: kernels, occupancy, torch.compile, Nsight, CUDA OOM, GPU interview prep, build-vs-buy. Also AMD MI355X/MI455X, Intel Gaudi 3, rail-optimised vs fat-tree, SONiC RoCEv2, cross-vendor TCO. Trigger even for casual phrasing. NOT for cloud-managed RAG with no NVIDIA component (rag-architect) or Bedrock model selection (fable5-architecture)."
---

# GPU & AI Infrastructure

Five domains, one skill. This file routes; the detail lives in `references/`.

## Gate 0: Intake before solution (mandatory)

Any request to plan, size, design, or propose a cluster, platform, or client solution runs the
enterprise-delivery intake and Gate 1 BEFORE any hardware, vendor, topology, or BOM content.

1. Load the `enterprise-delivery` skill. Read its `references/intake-and-lifecycle.md` and
   `references/delivery-phases-and-gates.md` (they live in that skill, not in this one).
2. Produce the Normalised Requirements block, the intake dimensions table, and the Gap and
   Assumption Register from whatever the user has given.
3. Add GPU-specific discovery: workload type (pre-train / continued pre-train / fine-tune / inference),
   why on-prem, facility power and cooling, existing estate (network, compute, storage, tooling),
   operating model after go-live, utilisation forecast, timeline vs hardware lead times.
4. Challenge the framing. A request naming a solution ("a GPU cluster for training") is not a
   requirement. Test whether the client needs to train at all.
5. Ask one question at a time. Stop at Gate 1. No sizing, vendor, or topology content until the user
   confirms requirements.

Exempt: pure knowledge questions ("what is NVLink", "how does SHARP work"), CUDA/code help, and
requests where the user says intake is done or supplies a confirmed requirements set.
If in doubt, run intake.

Do not open replies with validation ("you're right"). Go straight to the work.

## Routing

| Question type | Read |
|---|---|
| Cluster sizing, interconnect, storage, NVIDIA software stack, orchestration, presales BOM | `references/gpu-cluster-sizing.md` |
| VAST Data: DASE architecture, protocols, AI OS stack, Nvidia certification, positioning vs DDN/WEKA/Pure, objections | `references/storage-vast.md` |
| On-prem / air-gapped / hybrid / sovereign deployment, DGX vs HGX, open-weight model selection, inference servers, client positioning | `references/on-prem-hybrid.md` |
| NVIDIA RAG Blueprint: NIM, NeMo Retriever, Milvus, orchestrator, guardrails | `references/nvidia-rag-blueprint.md` |
| CUDA/Triton code, profiling, OOM, kernel performance, architect-level GPU conversation | `references/cuda-programming.md`, then `references/cuda/{kernel-level,python-level,architect-conversation}.md` |
| AMD Instinct (MI300X to MI455X/Helios), Intel Gaudi 3 and Crescent Island, multi-vendor comparison, rail-optimised vs fat-tree topology, SONiC RoCEv2 config | `references/multi-vendor-platforms.md` |
| AISim simulated inference sizing, NIM fit check and POC validation chain (select, deploy, smoke check, benchmark, tune), gang scheduling, Slurm/K8s multi-node training gotchas | `references/nvidia-agent-skills.md` |

Cross-cutting defaults:
- Sizing questions start from workload classification (training vs fine-tune vs inference) before any
  hardware talk — the methodology is in gpu-cluster-sizing.
- Client-facing framing: state the hardware experience boundary honestly; lead with transferable workload
  sizing methodology from cloud-managed production AI. Never speculate beyond the boundary.
- Cost/ROI and build-vs-buy framing lives in cuda/architect-conversation.md and finops-for-ai.
- Storage vendor questions: pick the platform from the selection table in gpu-cluster-sizing first, then
  read the vendor file. Vendor files carry a "Last verified" date and per-claim confidence. Re-verify any
  Medium or Low claim, and anything older than 90 days, before it goes into a client document.

## Verify before output (mandatory for sizing, BOM, proposal and BOM-review outputs)

Run every check before the answer goes out. End the output with a short **Sizing trace** block
showing the arithmetic. A figure without a trace does not go in the output.

1. **GPU count traces to the workload.** Show: Step 1 class → Step 2 memory (weights + KV cache at
   peak concurrent sessions, or 16 B/param training state + activations) → ÷ VRAM per card → ×
   1.2–1.5 overhead. If the model fits on one GPU, say so first, and justify each GPU above one
   (throughput SLA, HA, concurrency), with the number behind it. For inference, the throughput
   number comes from an AISim simulation (`references/nvidia-agent-skills.md`) when available,
   marked `[simulated]`, with the mean-not-percentile caveat. A measured POC benchmark replaces it
   before hardware commitment. Multi-vendor comparisons: every vendor on the same evidence tier
   (memory arithmetic, simulated, or measured). AISim models NVIDIA only, so either drop the
   simulated figures from the comparison or state in the table which rows carry them.
   Air-gapped or sovereign clients: AISim runs outside the enclave (nvidia-agent-skills.md, section 1).
2. **Interconnect matches parallelism.** NVLink or NVSwitch only where tensor parallelism, expert
   parallelism, or prefill/decode KV transfer (disaggregated serving) spans GPUs.
   InfiniBand or RoCE only where a job spans nodes. For inference with a single-GPU model, a
   multi-node fabric needs a stated reason.
3. **Storage derives from the workload, not a flat target.** Training: checkpoint write/restore
   (~14 B/param) plus read derived from tokens/sec. Inference/RAG: model files + corpus + vector
   index + logs, with growth. Show capacity arithmetic. A PB-scale figure for an inference workload
   needs an explicit driver.
4. **Freshness.** Flag every generation, price, lead-time or vendor claim rated Medium/Low, or last
   verified more than 90 days ago, inline as `[re-verify]`.
5. **Facility.** Power (kW per node) and cooling type stated against the facility discovery answers.
   If discovery has no facility data, list it as an open gap, not an assumption.
6. **Structure.** Client proposals use the four headers: Compute Platform, Network Fabric,
   Services: Deployment & Integration, Support & Governance.
7. **Boundary.** No hardware claim beyond what the references support. Unverified figures carry
   `[unverified]`. Simulated figures carry `[simulated]`.
8. **POC validation.** Any inference POC scope names the measured steps: NIM fit check, deploy,
   smoke check, benchmark against the client's SLA, tune only if it misses
   (`references/nvidia-agent-skills.md`, section 2). A NIM fit verdict of `unknown` stays unknown.

When reviewing someone else's BOM: run Steps 1–4 from the workload first, without looking at the
proposed BOM, then diff the two and explain each gap line by line.

## Known failure cases

One line per case: what went wrong → the rule it adds. Add a line each time a review catches a
sizing error, here or in a client document.

- Phase 1 on-prem LLM assistant (<16B model, ~1,000 users, document chat) proposed at 16× H200
  with NVLink bridging and ~1.5 PB storage. The workload needed single-GPU inference sizing. →
  Size from the workload before reading any proposed BOM (see Verify, BOM review). Treat user count
  as total users, not concurrent sessions, until discovery confirms peak concurrency.
- TCO example claimed on-prem beat 3-year reserved cloud at 18–24 months while its own table showed
  reserved cheaper over 3 years, and scaled reserved cost by utilisation. → Check that every
  conclusion follows from its own table; reserved and committed cloud spend does not scale with use.
- B300 memory carried as ~262 GB, derived from a product-page system total, while NVIDIA's user
  guide states 288 GB per GPU. → Take per-GPU figures from the user guide or datasheet, not by
  dividing a marketing total.
- Vendor reference architectures (SuperPOD, NVL72) arrive in a proposal as a starting point. →
  A reference architecture is a ceiling pattern for training at scale, never a default for
  inference. Cite it only when the workload trace reaches it.

## Known reference issues

Fixed 2026-10-13: generation table (Blackwell, Blackwell Ultra, Rubin status), checkpoint sizing
(~14 bytes/param, ~0.98 TB for 70B; training state 16 bytes/param), and storage read targets (now
derived from tokens/sec, checkpoint write and restore, cross-checked to NVIDIA SuperPOD B200 guidance).

Still open:
- gpu-cluster-sizing.md Generation Status was last verified 2026-10-13. Re-verify after 2027-01-11, and
  re-verify Medium/Low rows (Rubin, lead times, derived FLOPS) before any client output.
- gpu-cluster-sizing.md worked examples (BOM, TCO, time-to-train) use H100 constants. Fixed
  2026-12-07: TCO break-even rewritten as formulas (reserved cost no longer scaled by utilisation,
  power from node draw, AWS P5 rates updated). On-prem CapEx and AWS on-demand/reserved rates are
  still planning figures; re-price before client use.
- NVL72 rack power added 2026-12-07 from OEM documents (Supermicro GB200, Lenovo GB300). Rack
  weight has no official NVIDIA figure in the file: get the OEM's installed weight.
- MIG profiles cover A100 through B300 as of the 2026-11-04 MIG guide. GB300 NVL72 (rack) is not
  in that guide's profile tables; check `nvidia-smi mig -lgip` on target hardware.
- multi-vendor-platforms.md: generation tables for AMD (MI300X to MI455X/Helios) and Intel (Gaudi 3,
  Crescent Island, Jaguar Shores) added 2026-12-07. Re-verify after 2027-03-07. Still open: Helios
  rack power and weight, MI450X specs, Crescent Island memory, current ROCm version, Gaudi 3 driver
  status; the older sections A–F carry no verification date.
- on-prem-hybrid.md mid-market script: unsupported 18–24-month break-even at 10M tokens/day
  replaced 2026-12-07 with the break-even formula.
- nvidia-agent-skills.md tracks AISim 0.14.0 and AIPerf 0.13.0 from NVIDIA/skills commit 4c28452
  (2026-12-04). Re-verify after 2027-03-06. AISim sizing and TAO skills carry 1-task evaluations;
  treat their procedures as sound and their outputs as needing confirmation. AISim tested
  2026-12-06/07 at 5 and 100 req/s, including ladder refinement and a fine headroom scan
  (lessons in nvidia-agent-skills.md, Tested runs). Not yet exercised: memory-limit handling,
  exit 3/4, fallback rows.

## Replaces

Merged 2026-07-11 from: nvidia-gpu-architect, on-prem-hybrid-ai, nvidia-rag-architect, cuda-programming.
Original content preserved verbatim in references. Delete those four skills when deploying this one.