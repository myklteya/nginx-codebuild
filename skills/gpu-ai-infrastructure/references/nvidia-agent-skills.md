# NVIDIA Agent Skills: AISim sizing, NIM validation chain, orchestration notes

Source: github.com/NVIDIA/skills, commit 4c28452 (2026-12-04). Apache-2.0 / CC-BY-4.0.
Last verified: 2026-12-07 (commit, GPU types and backends checked against the AISim 0.14.0 package). Re-verify after 2027-03-06: AISim and AIPerf versions move fast.

Install a skill into Claude Code locally:
`npx skills add NVIDIA/skills --skill <name> --agent claude-code`

These skills run tools (AISim, AIPerf, kubectl, Docker). This file records what they do and the
rules worth carrying into sizing and POC work. It does not replace the Sizing trace arithmetic in
SKILL.md.

## Evidence behind each skill

| Skill | NVIDIA evaluation | Weight to give it |
|---|---|---|
| aisim-gpu-selection-and-sizing | 2026-12-02, 1 task | Thin. Treat procedure as sound, verify numbers |
| aisim-deployment-search | 2026-12-02, 1 task | Thin |
| nim-select | 2026-11-26, 36 tasks | Reasonable |
| nim-deploy | 2026-11-25, 29 tasks | Reasonable |
| nim-smoke-check | 2026-11-25, 31 tasks | Reasonable |
| nim-benchmark | 2026-11-25, 24 tasks | Reasonable |
| nim-tune | 2026-11-25, 24 tasks | Reasonable |
| tao-run-on-kubernetes | 2026-11-20, 1 task | Thin |
| mcore-run-on-slurm | 2026-05-29 | Older; check against current Megatron-LM |
| nemo-mbridge-multi-node-slurm | 2026-06-02 | Older |

---

## 1. AISim: simulated sizing evidence

AISim (formerly AIConfigurator, then AISimulate) predicts serving throughput and latency on CPU.
No GPUs needed. Use the `aisim` package and CLI only; ignore the legacy `aiconfigurator` command.

### Two questions, two skills

| Question | Skill |
|---|---|
| How many GPUs of which type for this model, request rate and SLA? Can these 8 GPUs carry 100 req/s? | aisim-gpu-selection-and-sizing |
| GPUs already fixed. Best config on them: aggregated vs disaggregated, TP/EP shape, vLLM vs SGLang? | aisim-deployment-search |

### Where it fits the Sizing trace

The Sizing trace (SKILL.md, Verify step 1) derives GPU count from memory: weights + KV cache ÷ VRAM
× overhead. Memory gives the floor. Every GPU above the floor needs a throughput or latency number.
AISim supplies that number for inference workloads, labelled **simulated**.

Order: memory arithmetic first, then AISim for the throughput SLA, then a measured POC (section 2)
before a client commits to hardware.

### Inputs it needs (from the client, never invented)

- Model (Hugging Face ID). About 95 models ship with AISim; others fetch `config.json` from
  huggingface.co (gated models need `HF_TOKEN`). Air-gapped environments: bundled models only.
- GPU types. Modelled: `b200_sxm`, `b300_sxm`, `gb200`, `gb300`, `h200_sxm`, `h100_sxm`; deployment
  search adds `h100_pcie`, `a100_sxm`, `a100_pcie`, `a30`, `l40s`, `l4`, `b60`,
  `rtx_pro_6000_server` with patchier backend coverage. GB200/GB300 modelled as 4-GPU NVLink nodes,
  so counts above 4 span nodes. NVFP4 checkpoints need a Blackwell type; on Hopper every candidate fails.
- Backend: one per run (vLLM default, SGLang, TensorRT-LLM; all three confirmed in the AISim
  0.14.0 support matrix). AISim 0.14.0 models vLLM 0.30.0 on the Hopper and Blackwell fleet;
  operations without 0.30.0 data back-fill from earlier collections. Record the backend version
  from the recommendation and flag it if the client runs a different one.
- Load as a **request rate** (Poisson or constant) plus input and output token lengths. A fixed
  concurrency or a recorded trace is out of scope for the sizing skill: ask for the request rate.
- SLA: `ttft_ms`, `itl_ms` (checked against mean TPOT), or `e2e_ms` alone.
- Required SLA-compliant throughput (`min_goodput_rps`) and required compliance share (e.g. 99%).
  A request rate alone does not say how many late requests the client accepts: ask.
  Set `min_goodput_rps` and the headroom `--min-goodput-share` 2–3% below the planned rate
  (e.g. 97 for 100 req/s, share 0.97). A finite run keeps finishing requests after the arrival
  window closes, so measured goodput lands slightly under the offered rate. A floor equal to
  99% of the rate leaves no slack and produces false fails at high load.
- Price per GPU-hour, optional. Never invent prices.

Derived, state them: `context_length` = next power of two at or above longest input + output.
Observation window at least 300 s (request count = rate × 300); shorter runs miss queue build-up.

### Air-gapped, sovereign and classified clients

- Installing AISim needs network access: pip fetches the wheel from `pypi.nvidia.com` (and
  `bootstrap.pypa.io` when pip is missing). Models outside the bundled ~95 fetch `config.json` from
  huggingface.co; `HF_HUB_OFFLINE` does not stop that fetch.
- Run AISim on a connected workstation outside the enclave. Inputs it needs: public model
  architecture, GPU type, token lengths, request rate, SLA. None of these need client data.
- Before running, confirm with the client that the request rate, token lengths and SLA are not
  themselves sensitive. If they are, use rounded or synthetic values, and label the result as such.
- Classified or OFFICIAL-SENSITIVE engagements: get the security lead's agreement before workload
  parameters leave the client environment, even in abstract form.
- The NIM chain (section 2) pulls images from nvcr.io or a mirror. In an air-gapped enclave, plan a
  mirrored registry and pre-staged weights as POC prerequisites.

### Multi-vendor comparisons

AISim models NVIDIA GPUs only. No equivalent simulator is covered here for AMD Instinct or Intel
Gaudi. Comparing simulated NVIDIA figures with arithmetic-only figures for other vendors makes
NVIDIA look better evidenced, not better. Compare every vendor on the same tier: memory arithmetic
for all, or measured vendor benchmarks for all. If simulated NVIDIA figures appear, mark the
evidence tier in its own column.

### What the output means and does not mean

- GPU count = "smallest qualifying configuration found in the tested search space". Not a proof
  of the minimum. Exit 1 means nothing qualified up to the largest budget tried, never "impossible".
- Headroom scan at 1.0x, 1.25x, 1.5x, 2x the planned rate. Report "qualifies at tested loads up to
  N x". Says nothing about untested points between or beyond.
- SLA checks use **aggregate means, not percentiles**. A client P99 SLA is not covered; state it.
- E2E and TTFT/TPOT SLAs run separately in AISim 0.14.0. Two 99% shares give as little as 98%
  joint compliance. A joint requirement stays unestablished.
- Static deployment at one load. No autoscaling.
- If the AISim log shows "Loading low-fidelity fallback rows" or "No exact CLI args template",
  some operations used substituted data. Disclose it.
- AISim 0.14.0 has a `min_gpus` bug where one large-budget search misses smaller answers (fixed
  after 0.14.0, ai-dynamo/aisim PR #913). The skill's `size_ladder.py` works around it by stepping
  budgets 1, 2, 4, 8, 16.
- Resources: about 1 GB RAM per parallel candidate. A 16 GB RAM, 4-CPU container ran every
  tested run below with no memory or CPU overrides.
- **Read every headroom fail reason before reporting it.** A row failing on goodput share while
  compliance is 100% is run-down time at the end of the window, not a capacity limit. Report it
  as "latency SLA met at N x; goodput floor missed by run-down time", and check the latency margin
  (mean TPOT vs `itl_ms`). Only a fail on compliance share or on the SLA itself marks a capacity limit.

### Tested runs (2026-12-06/07, three runs)

**Run 1: light load**

AISim 0.14.0 via the NVIDIA skill, on a Claude Code environment with pypi.nvidia.com allowed.
Qwen/Qwen3.5-35B-A3B, vLLM, Poisson 5 req/s, 2048 in / 256 out, 1,500 requests (300 s),
SLA TTFT 500 ms / ITL 50 ms, compliance 0.99, goodput share 0.99.

| GPU | Ladder | Headroom result | Mean TTFT / TPOT at 1.0x | Wall time (ladder + scan) |
|---|---|---|---|---|
| b200_sxm | 1 GPU at budget 1, 9/9 candidates feasible | pass at 1.0, 1.25, 1.5, 2.0x | 34 ms / 5.5 ms | 30 s + 19 s |
| h200_sxm | 1 GPU at budget 1, 9/9 candidates feasible | pass to 1.5x; 2.0x "fail" | 60 ms / 10.4 ms | 21 s + 16 s |

Both picks: aggregated vLLM, TP1, DP1, EP1. No warnings, no fallback rows.

The H200 2.0x row: 3,000/3,000 requests met the SLA (mean TPOT 22 ms vs 50 ms limit), but the run
took 304 s for a 300 s window, so goodput read 9.86 rps = 98.6% < 0.99. That is run-down time,
not capacity, and it set the goodput-floor rule above.

**Run 2: heavy load.** Same model and backend. Poisson 100 req/s, 4096 in / 512 out, 30,000
requests (300 s), SLA TTFT 500 ms / ITL 30 ms, `min_goodput_rps` 97, compliance 0.99, goodput share 0.97.

| GPU | Ladder (budgets 1, 2, 4, 8, 16) | Answer | Wall time |
|---|---|---|---|
| b200_sxm | budgets 1–8 infeasible; budget 16 qualified 5 of 16 candidates | 8 GPUs, disaggregated vLLM: 2 prefill + 2 decode workers, each TP1 DP2 EP2 | 754 s ladder + 63 s scan |
| h200_sxm | every budget infeasible, exit 1 | none up to 16 GPUs | 671 s |

B200 8-GPU headroom:

| Load | Compliant share | Goodput share | Mean TTFT | Mean TPOT | Status |
|---|---|---|---|---|---|
| 1.0x | 1.000 | 0.985 | 109 ms | 15.3 ms | pass |
| 1.25x | 0.9999 | 0.981 | 248 ms | 20.7 ms | pass |
| 1.5x | 0.008 | 0.007 | 9,567 ms | 27.2 ms | fail (queue build-up) |
| 2.0x | 0.002 | 0.002 | 62,554 ms | 27.4 ms | fail |

H200 closest misses at budget 16: 16 GPUs met both mean bounds (TTFT 467 ms, TPOT 15.7 ms) but only
20,599 of 30,000 requests met the SLA individually (69%), goodput 67.5 rps vs 97 needed.

**Lessons from the two runs (rules for sizing work):**

1. **Goodput floor slack is required, not optional.** B200 at 1.0x had 100% compliance and 0.985
   goodput share. A 0.99 floor would have failed a configuration with zero late requests.
2. **Means pass, requests fail.** H200 met both mean latency bounds while 31% of requests missed the
   SLA. The compliance share is the gate. Never present a mean-only pass as meeting a client SLA.
3. **Ladder answers depend on the sample.** B200 budget 8 found nothing; budget 16 then found an
   8-GPU configuration. The skill warns: a failed step is not proof nothing fits. Report the count
   as "8 GPUs, smallest found"; smaller counts are not ruled out, only not found. Run 3 (below)
   tested 5, 6 and 7 GPUs directly and found nothing, which strengthens 8 without proving it.
4. **Exit 1 is not "impossible".** H200 exit 1 means no sampled candidate up to 16 GPUs qualified.
   Report the closest misses and what limited them (here: per-request compliance and goodput).
5. **Capacity cliffs are sharp.** B200 went from 248 ms mean TTFT at 1.25x to 9.6 s at 1.5x. The
   default steps (1.0, 1.25, 1.5, 2.0) left the cliff between 1.25x and 1.5x. Run 3 placed it
   between 1.3x (pass) and 1.4x (37.8% compliant). For client work, always add finer steps
   between the last pass and the first fail, and state the growth headroom the client needs
   before choosing a count. [own recommendation, not in the NVIDIA skill]
6. **The pick shapes the fabric.** The B200 answer is disaggregated with expert parallelism. KV
   transfer between prefill and decode workers and EP all-to-all both need NVLink within the node
   (8 GPUs = one HGX/DGX B200 node). Check SKILL.md Verify step 2 against the simulated config, not
   only against TP.
7. **Generation matters for tight ITL.** At ITL 30 ms and 100 req/s, Hopper found no qualifying
   configuration up to 16 GPUs while Blackwell qualified at 8. A generation comparison belongs in
   the proposal when the SLA is tight.
8. **Timing:** heavy loads take 11–13 min per GPU type for the ladder on CPU, about 1 min per
   headroom scan. Light loads take under a minute.

**Run 3: refinement and cliff check.** Same workload as run 2, B200 only.

- Ladder with `--budgets 4,16`: budget 4 infeasible, budget 16 qualified 8 GPUs, then refinement
  ran budgets 5, 6, 7 (16 candidates each, all infeasible). Answer unchanged: the same 8-GPU
  disaggregated configuration with identical metrics, so the search repeats for the same config.
  Exit 0, no warnings, no fallback rows. Wall time 839 s.
- Headroom at 1.3x and 1.4x on the 8-GPU answer (wall time 31 s):

| Load | Compliant share | Goodput share | Mean TTFT | Mean TPOT | Status |
|---|---|---|---|---|---|
| 1.3x | 0.996 | 0.976 | 282 ms | 22.2 ms | pass |
| 1.4x | 0.378 | 0.368 | 620 ms | 26.5 ms | fail (TTFT, compliance, goodput) |

Use: to test whether fewer GPUs fit, start `--budgets` below the answer and let refinement walk
up to it. Refinement only tests budgets between the last failure and the answer's GPU count; with
the default 1, 2, 4, 8, 16 and an 8-GPU answer it has nothing to test.

Exercised across the three runs: ladder steps 1–16, refinement, exit 0 and exit 1, closest-miss
reporting, the sampling warning, headroom pass and fail rows, fallback disclosure fields (empty in
all runs). Still not exercised: memory-limit handling, exit 3 and exit 4, and any run with
fallback rows.

Results: repo `myklteya/nginx-codebuild`, branch `claude/aisim-environment-setup-7v0bm5`.
Run 1 JSON in `aisim-results/`; runs 2 and 3 JSON, config and timings in
`aisim-results/qwen3.5-35b-a3b-100rps/` (run 3: `*-refine.json`, `*-fine.json`).

Install note: the PyPI `aisim` package is a stub that downloads the real wheel from
pypi.nvidia.com at install time; a network allowlist without that host fails the install.

### Wording for client documents

"Simulated with NVIDIA AISim [version] on CPU. Mean latency, not tail. To be confirmed by a
measured benchmark on target hardware during the POC." Carry `[simulated]` next to each figure,
in the same way as `[unverified]`.

---

## 2. NIM validation chain: POC and delivery

Five skills in sequence. Each gates its risky step behind an explicit approval.

| Step | Skill | Does | Never does |
|---|---|---|---|
| 1 | nim-select | Checks a NIM image and profile fit the target GPUs, from the NIM Metadata API, matched by GPU PCI ID | Pull, run, deploy; estimate VRAM from parameter count |
| 2 | nim-deploy | Deploys via Docker, Helm (nim-llm) or NIM Operator; verifies ready + smoke test | Pick a kube context or namespace; stop containers it did not create |
| 3 | nim-smoke-check | Tests documented features: health, chat, streaming, tools, reasoning, JSON schema, images, low concurrency | Change the deployment; load test |
| 4 | nim-benchmark | Speed via AIPerf 0.13.0, accuracy via NeMo Gym (pinned by digest), vs optional baseline | Deploy or tune |
| 5 | nim-tune | Tunes runtime settings of a running vLLM-backed NIM on measured AIPerf evidence | Claim a speedup without an untuned baseline |

### Rules worth adopting for any POC

- **Fit verdicts are three-valued.** `fits`, `unknown`, `does_not_fit`. A profile not built for or
  tested on the exact GPU is `unknown`, never "probably fits". Same discipline as `[unverified]`.
- **Memory arithmetic vs NIM fit.** Sizing-trace arithmetic answers "roughly how much hardware" at
  proposal stage. nim-select answers "does this exact image and profile run on these GPUs". Do not
  use either to stand in for the other.
- **Pin versions.** A NIM profile ID belongs to one image version: pin `:2.1.4`, never `latest` or
  a moving alias such as `1.7`.
- **Done means ready and smoke test passed**, not "applied".
- **Baseline before tuning.** Measure the untuned NIM first: same node, image, workload, AIPerf
  version, client. Promote a setting only with a `better` verdict over 3+ repeats, proof the setting
  engaged, and the latency target met. Never recommend a faster config that misses the target.
- **Tuning vs profile selection.** One runtime setting per candidate is tuning. Changing profile,
  TP, PP or replica count is profile selection; report it separately.
- **Speculative decoding** comes after engine settings, on a real text dataset. Precision or
  speculative-decoding winners need an accuracy check before promotion.
- **Benchmark reporting.** Every score carries its 95% range. `inconclusive` means "not proven",
  never pass. Ask for a baseline once at intake; no baseline, no verdict, numbers only.
- **Secrets** never on a command line or in a file: pass variable names only.

### POC scope template

1. nim-select on the client's target GPUs → image, pinned tag, profile ID, verdict.
2. nim-deploy on the agreed platform (Docker for single host, NIM Operator for Kubernetes).
3. nim-smoke-check → feature matrix for the model the client needs (tools, JSON schema, vision).
4. nim-benchmark with the client's input/output lengths and concurrency → measured TTFT, ITL,
   throughput, with ranges. Compare against the AISim prediction from the proposal.
5. nim-tune only if step 4 misses the SLA, and only on vLLM-backed NIMs.

---

## 3. Orchestration notes (training jobs)

These skills run training jobs; they are not platform design guides. Facts worth carrying:

### Kubernetes multi-node (tao-run-on-kubernetes)

- Plain Kubernetes Indexed Jobs have **no gang scheduling**. On a shared cluster a multi-node job
  starts partially and rank 0 hangs waiting for peers. For all-or-nothing scheduling, add
  **Volcano** or **Kueue** (Kueue adds quotas and queues on top). Raise it in discovery for any
  multi-tenant training cluster.
- Elastic restart after node loss: Kubeflow Training Operator (`PyTorchJob`). MPI/Horovod: MPI Operator.
- Indexed Job stable pod hostnames need Kubernetes 1.28+.
- PyTorch rendezvous port 29500 open pod-to-pod; restrictive NetworkPolicies block it.
- Multi-NIC or RDMA nodes: set `NCCL_SOCKET_IFNAME` / `NCCL_IB_HCA` in the container env.
- Requires GPU Operator or device plugin. Image-pull secrets for nvcr.io created explicitly per namespace.

### Slurm (mcore-run-on-slurm, nemo-mbridge-multi-node-slurm)

- Code, data, checkpoints, logs on a shared filesystem (NFS, Lustre) visible to every node.
  Node-local log paths vanish at job exit.
- One `srun` task per node with `torch.distributed.run`, or srun-native (`--ntasks-per-node=8`)
  for NeMo Megatron-Bridge, which derives RANK, WORLD_SIZE, MASTER_ADDR from SLURM variables.
- Containers via Pyxis + Enroot (matches the Slurm section in gpu-cluster-sizing.md).
- `CUDA_DEVICE_MAX_CONNECTIONS` for Megatron-LM:
  - Hopper/Ampere with TP>1 or CP>1, non-FSDP: `1` (code asserts otherwise).
  - Blackwell: no effect.
  - Torch-FSDP2 or Megatron-FSDP: must not be `1`.
  - `overlap_moe_expert_parallel_comm` enabled: `32`.
- NCCL failure with no Python traceback: check allocation, port reachability, MASTER_ADDR
  resolution, identical command across ranks.
- Shape/divisibility errors: `WORLD_SIZE = TP × DP × CP × PP`; `num_attention_heads % TP == 0`.
