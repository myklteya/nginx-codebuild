
# NVIDIA GPU Infrastructure Architect

Expertise for designing, sizing, and validating enterprise GPU infrastructure for LLM training, inference, fine-tuning, and agentic AI workloads. Covers pre-sales sizing, cluster architecture, interconnects, storage, software stack, and POC validation.

## Generation Status (read first)

**Last verified: 2026-10-13** (generation and lead-time rows). B300 memory and power, NVL72 rack power, MIG profiles and AWS rates re-checked 2026-12-07. Re-verify anything in this section older than 90 days, and every Medium or Low row, before it goes into a client document.

The sizing method in this file is generation-agnostic. The worked examples (memory, time-to-train, BOM, TCO) use H100 constants because that is where the method was built. Swap in the constants below for current-generation proposals.

| Generation | Status at last verification | Confidence | Source |
|---|---|---|---|
| Hopper (H100, H200) | Installed base and still sold. Price and lead time pressure has eased versus 2024-25. | Medium | GPUSmith market summary, Jul 2026 |
| Blackwell (B200, GB200 NVL72) | Current volume platform. DGX B200 is the current DGX SuperPOD reference. | High | NVIDIA DGX B200 page and SuperPOD B200 RA |
| Blackwell Ultra (B300, GB300 NVL72) | Shipping. GB300 rack-scale supply concentrated with hyperscalers and top neoclouds in mid-2026. | Medium | NVIDIA DGX B300 / GB300 pages; GPUSmith Jul 2026 |
| Rubin (Vera Rubin NVL72) | NVIDIA states full production from mid-2026, partner systems targeted H2 2026. Enterprise delivery likely 2027 due to allocation order. HBM4 supply is a stated risk. | Medium | NVIDIA CEO statements reported Jul 2026; vendor analysis Jun 2026 |
| Rubin Ultra (Kyber NVL144) | Roadmap, H2 2027. Unconfirmed reports of slip. | Low | Vendor analysis Jun 2026 |

**Lead times (verify at quote time with the distributor, they move monthly):** OEM B300 servers reported at 8-12 weeks in mid-2026 (Low confidence, single vendor source). Rack-scale GB200/GB300 NVL72 is allocation-driven, not lead-time-driven: capacity coming online in Q3 2026 was reported as already booked (Medium). NVIDIA's own filings warn of lead times over 12 months in constrained periods. Never put a lead time in a proposal without a dated distributor quote behind it.

**Current-generation constants for the sizing formulas:**

| Constant | H100 SXM5 | B200 | B300 (Blackwell Ultra) | Confidence |
|---|---|---|---|---|
| HBM per GPU | 80 GB | 180 GB | 288 GB (DGX B300 user guide: 8 × 288 GB = 2.3 TB; the DGX B300 product page lists 2.1 TB total, so quote 288 GB per GPU and check the system total per SKU) | High |
| HBM bandwidth per GPU | 3.35 TB/s | 8 TB/s | ~8 TB/s (derived from GB300 NVL72 rack total) | High / Medium |
| NVLink per GPU | 900 GB/s (NVLink 4) | 1.8 TB/s (NVLink 5) | 1.8 TB/s (NVLink 5) | High |
| Dense FP8 per GPU | ~1.98 PF | ~4.5 PF | ~4.5 PF | Medium (derived: NVIDIA quotes sparse, dense = half) |
| Dense BF16 per GPU | 989 TF | ~2.25 PF | ~2.25 PF | Medium (derived as half of dense FP8, not stated directly) |
| Dense FP4 per GPU | n/a | ~9 PF | ~13.5 PF | High (NVIDIA states dense FP4 at system level) |
| Node NIC | ConnectX-7 400G | ConnectX-7 400G | ConnectX-8 800G | High |
| DGX node power | 10.2 kW | 14.3 kW max | 14.5 kW (user guide; 15 kW system max; product page says ~14 kW) | High |

Rubin per-GPU figures in circulation (288 GB HBM4, ~22 TB/s, NVLink 6 at 3.6 TB/s per GPU) come from vendor and press sources, not an NVIDIA datasheet seen here. Treat as Medium until NVIDIA publishes a datasheet.


## Sizing Methodology: Start Here

Use a model-driven approach. Work top-down from workload requirements.

### Step 1 — Workload Classification

| Workload | Key Driver | Primary Constraint |
|----------|-----------|-------------------|
| Pre-training (large) | FLOPS, throughput | GPU memory, interconnect bandwidth |
| Fine-tuning (SFT/RLHF) | Sequence length, batch size | GPU memory |
| Inference (batch) | Latency SLA, throughput (tokens/sec) | GPU memory, compute |
| Inference (real-time) | P95 latency | Memory bandwidth |
| Embedding / RAG retrieval | Throughput, batch size | GPU memory, I/O |

### Step 2 — GPU Memory Sizing

**Model memory formula (BF16/FP16):**
```
Model weights (GB) = Parameters (B) × 2 bytes
Gradients          = 2 bytes/param (BF16)
Optimizer states   = 12 bytes/param (Adam mixed precision: FP32 master weights 4 + momentum 4 + variance 4)
Training state     = 16 bytes/param total, before activations
Activations        = workload-dependent (sequence length, micro-batch, recomputation); size separately
KV cache (inference) = 2 × layers × KV heads × head_dim × seq_len × batch × 2 bytes
```

**Quick reference** (training column is the 16 bytes/param training state, excluding activations; FSDP/ZeRO shards it across GPUs, it does not shrink it):

| Model Size | Inference (FP16) | Training state (16 B/param) |
|------------|-----------------|------------------------|
| 7B  | ~14 GB  | ~112 GB |
| 13B | ~26 GB  | ~208 GB |
| 34B | ~68 GB  | ~544 GB |
| 70B | ~140 GB | ~1.12 TB |
| 405B | ~810 GB | ~6.5 TB |

**GPU memory per card:**

| GPU | VRAM | Bandwidth | Notes |
|-----|------|-----------|-------|
| B300 (Blackwell Ultra) | ~262 GB HBM3e usable | ~8 TB/s | Current top of range, ConnectX-8 800G. See Generation Status |
| B200 | 180 GB HBM3e | 8 TB/s | Current DGX SuperPOD reference |
| GB200 / GB300 NVL72 | 72 GPUs per rack, 20 TB HBM3e (GB300) | 576 TB/s rack (GB300) | Rack-scale, direct liquid cooling required (GB300: ~90% of heat to liquid, ~10% to air), single NVLink domain |
| H100 SXM5 | 80 GB HBM3 | 3.35 TB/s | Hopper, large installed base |
| H100 PCIe | 80 GB HBM2e | 2 TB/s | Lower cost, reduced NVLink |
| H200 SXM | 141 GB HBM3e | 4.8 TB/s | Inference-optimised, larger models |
| A100 SXM4 | 80 GB HBM2e | 2 TB/s | Previous gen, still widely deployed |
| L40S | 48 GB GDDR6 | 864 GB/s | Inference, cost-optimised |
| GH200 | 96 GB + 480 GB | 4 TB/s (NVLink-C2C) | CPU+GPU unified memory |

### Step 3 — Parallelism Strategy

| Strategy | When to use | Interconnect requirement |
|----------|------------|------------------------|
| Tensor Parallelism (TP) | Model too large for 1 GPU | NVLink (same node) |
| Pipeline Parallelism (PP) | Extreme model depth | InfiniBand (cross-node) |
| Data Parallelism (DP) | Standard scaling | InfiniBand |
| Sequence Parallelism | Long context (>8K tokens) | NVLink + IB |
| Expert Parallelism (MoE) | Mixture-of-experts models | NVLink + IB |

**Rule of thumb:** Tensor parallelism stays within a node (NVLink). Pipeline and data parallelism cross nodes (InfiniBand). Always fill NVLink bandwidth before reaching across the fabric.

### Step 4 — Cluster Sizing

```
GPUs required = ceil(Model memory / GPU VRAM) × parallelism overhead factor (1.2–1.5×)
Nodes         = ceil(GPUs / GPUs per node)
```

**DGX H100 node:** 8× H100 SXM5, 640 GB total VRAM, 900 GB/s NVLink 4.0 per GPU

**DGX B200 node:** 8× B200, 1,440 GB total VRAM, 1.8 TB/s NVLink 5 per GPU (14.4 TB/s aggregate), 14.3 kW max

**DGX B300 node:** 8× B300, ~2.1 TB total VRAM, 1.8 TB/s NVLink 5 per GPU, 8× ConnectX-8 800G, ~14 kW

**DGX SuperPOD scalable unit (SU):** 32 DGX nodes (256 GPUs) on a rail-optimised InfiniBand fabric. A DGX H100 SU holds ~20.5 TB aggregate VRAM; a DGX B200 SU holds ~46 TB.


## Interconnect Architecture

### NVLink (Intra-node)

| Generation | Bandwidth | GPUs | Notes |
|------------|-----------|------|-------|
| NVLink 6 | 3.6 TB/s per GPU | Rubin (Vera Rubin NVL72) | Medium confidence, press-sourced. Verify against NVIDIA datasheet |
| NVLink 5 | 1.8 TB/s per GPU | B200, B300, GB200/GB300 | NVL72 extends one NVLink domain across 72 GPUs in a rack |
| NVLink 4.0 | 900 GB/s total | H100 SXM | All-to-all via NVSwitch |
| NVLink 3.0 | 600 GB/s total | A100 SXM | 3rd gen NVSwitch |

NVSwitch provides non-blocking all-to-all connectivity within a DGX node. All 8 GPUs communicate at full NVLink bandwidth simultaneously. Use for tensor parallelism — never route TP traffic over PCIe or IB.

### InfiniBand (Inter-node)

| Generation | Port BW | Notes |
|------------|---------|-------|
| XDR 800 | 800 Gb/s | Quantum-X800 switching with ConnectX-8. Ships with DGX B300 and GB300 NVL72 |
| NDR 400 | 400 Gb/s | ConnectX-7. Standard on DGX H100 and DGX B200 |
| HDR 200 | 200 Gb/s | Previous gen, still common |

**Topology options:**

- **Fat-tree:** Full-bisection bandwidth, standard for HPC/AI. Highest cost. Use for training at scale.
- **Rail-optimised:** Each GPU rail connects to a dedicated IB switch tier. Matches DGX SuperPOD design. Reduces switch count vs fat-tree.
- **Dragonfly+:** Lower cost at extreme scale (1000s of nodes). Accepts some bisection bandwidth reduction.

**SHARP (Scalable Hierarchical Aggregation and Reduction Protocol):** Offloads collective operations (AllReduce) to the network switch. Reduces GPU idle time during gradient synchronisation. Always enable on NDR fabric for training clusters.

**UFM (Unified Fabric Manager):** Required for InfiniBand fabric management, telemetry, and congestion control. Include in every IB deployment.

### RDMA/RoCE (Ethernet alternative)

| Aspect | InfiniBand | RoCE v2 |
|--------|-----------|---------|
| Latency | ~600 ns | ~1–3 μs |
| Deployment | Dedicated fabric | Existing Ethernet |
| Cost | Higher | Lower |
| Complexity | Lower (dedicated) | Higher (requires DCB, PFC, ECN) |
| Use case | Training, high-density AI | Inference, cost-sensitive |

**RoCE requirements:** Priority Flow Control (PFC), Explicit Congestion Notification (ECN), DCQCN congestion algorithm. Requires RDMA-capable NICs (ConnectX-6/7).


## Storage Architecture for GPU Workloads

### GPUDirect Storage (GDS)

GDS creates a direct data path between storage and GPU memory, bypassing CPU and system memory. Eliminates CPU bottleneck for checkpoint reads/writes and dataset loading.

**Requirements:**
- NVIDIA driver ≥ 460, CUDA ≥ 11.4
- Compatible storage: local NVMe, VAST, WekaFS, GPFS/Spectrum Scale, Lustre, EXAScaler
- Compatible NICs: ConnectX-6/7 for RDMA-based storage

**When to specify GDS:** Any training cluster where checkpoint I/O or dataset loading is a bottleneck. Standard for DGX SuperPOD reference architectures.

### Storage Throughput Targets

Do not size storage from a flat per-GPU rule. Derive it from three numbers: dataset read rate, checkpoint write rate, and checkpoint restore rate. For text LLM training, checkpoints drive the storage spec, not the dataset.

**1. Dataset read (steady state).** `Read BW = tokens/sec × bytes per token`. Tokenised text is 2-4 bytes per token.
- 70B on 256× H100 at 50% MFU: ~301K tokens/sec cluster-wide, about 1.2 MB/s aggregate. Negligible.
- 8B on a single H100 at 50% MFU: ~10K tokens/sec, about 41 KB/s.
- Text datasets mostly fit in node page cache and local NVMe. Read pressure only becomes real for multimodal (image, video, audio) training, where samples are large and datasets exceed local cache.

**2. Checkpoint write.** A full training checkpoint holds BF16 weights plus FP32 master weights and both Adam moments: ~14 bytes/param (some frameworks save FP32 weights only, ~12 bytes/param). Gradients are not saved.

```
Checkpoint size     = Parameters × 14 bytes            (70B ≈ 0.98 TB; 405B ≈ 5.7 TB)
Synchronous write   = Checkpoint size / acceptable stall time
Asynchronous write  = Checkpoint size / checkpoint interval  (sustained average)
```

Synchronous checkpointing stops training while it writes (NVIDIA SuperPOD storage guidance states this directly). For 70B: a 60-second stall needs ~16 GB/s aggregate write, a 120-second stall needs ~8 GB/s. With asynchronous checkpointing (PyTorch DCP async, NeMo), the write leaves the critical path and the requirement drops to the average: ~0.54 GB/s at 30-minute intervals, ~1.6 GB/s at 10-minute intervals. Ask which the client's framework uses before sizing.

**3. Checkpoint restore.** After a failure, every rank reads the checkpoint back at once. Restoring 0.98 TB in 5 minutes needs ~3.3 GB/s aggregate read. At scale, restore is usually the binding read requirement for text workloads.

**Cross-check against NVIDIA DGX SuperPOD (B200) storage guidelines,** per 256-GPU scalable unit:

| Level | Workload profile | Aggregate read | Aggregate write | Per GPU (read / write) |
|---|---|---|---|---|
| Standard | Concurrent LLM and fine-tuning jobs, compute-bound, datasets mostly fit local cache | 40 GB/s | 20 GB/s | ~0.16 / ~0.08 GB/s |
| Enhanced | Concurrent multimodal training, I/O affects end-to-end time, datasets exceed local cache | 125 GB/s | 62 GB/s | ~0.49 / ~0.24 GB/s |

NVIDIA recommends write performance of at least half the read performance for LLM work. Use Standard for text LLM and fine-tuning clusters, Enhanced for multimodal. If your derived checkpoint numbers exceed these, the derived numbers win.

**Inference:** storage matters for model load time at scale-out and cold start (weights size / target load time), not steady state.

### Storage Platform Selection

| Platform | Type | Use Case | Notes |
|----------|------|----------|-------|
| VAST Data | All-flash NFS/S3 | Training, inference | GDS-native, NVIDIA certified |
| WekaFS | Parallel file system | Training at scale | High-throughput, low latency |
| GPFS / Spectrum Scale | Parallel FS | HPC + AI | Enterprise, complex ops |
| Lustre / EXAScaler | Parallel FS | Very large clusters | Open source base |
| NetApp ONTAP | NFS/NVMe-oF | Mixed workloads | Mature HA/DR |
| AWS EBS GP3/io2 | Block (cloud) | Cloud GPU nodes | GDS via EFA |
| AWS EFS | NFS (cloud) | Shared datasets | Not GDS-compatible |
| AWS FSx for Lustre | Parallel FS (cloud) | Cloud HPC/AI | GDS-compatible via RDMA |

**Multi-tenant storage:** Use namespaces, export policies, and quotas to isolate teams. Encrypt at rest (AES-256). Define per-tenant IOPS/bandwidth limits to prevent noisy-neighbour issues.


## NVIDIA Software Stack

### Training Stack

| Layer | Component | Notes |
|-------|-----------|-------|
| Framework | PyTorch + FSDP / DeepSpeed | Standard for LLM training |
| Communication | NCCL | GPU collective comms, uses NVLink + IB |
| Parallelism | Megatron-LM | Tensor + pipeline parallelism |
| Distributed | Horovod / torchrun | Data parallelism coordination |
| Containers | NGC containers | NVIDIA-optimised PyTorch, TF, etc. |

**NCCL tuning:** Set `NCCL_IB_HCA` to target InfiniBand HCAs. Set `NCCL_SOCKET_IFNAME` for Ethernet fallback. Enable `NCCL_NET_GDR_READ=1` for GDS paths.

### Inference Stack

| Component | Purpose | Notes |
|-----------|---------|-------|
| Triton Inference Server | Model serving, batching | Supports TensorRT, ONNX, PyTorch |
| TensorRT | FP8/INT8 optimisation | 2–4× throughput vs FP16 |
| NIM (NVIDIA Inference Microservices) | Pre-packaged model APIs | Includes Llama, Mistral, Nemotron. Fit and POC validation: see nvidia-agent-skills.md section 2 |
| TensorRT-LLM | LLM-optimised inference | Continuous batching, paged KV cache |
| vLLM | Open-source LLM serving | PagedAttention, widely adopted |

**Quantisation trade-offs:**

| Precision | Memory reduction | Accuracy impact | Use case |
|-----------|-----------------|-----------------|----------|
| FP16/BF16 | Baseline | None | Training, high-accuracy inference |
| FP8 | 2× | Minimal | H100/H200 and Blackwell inference |
| FP4 (NVFP4) | 4× | Model-dependent, validate on client eval set | Blackwell and later only (hardware FP4) |
| INT8 | 2× | Small | Throughput-optimised inference |
| INT4 (GPTQ/AWQ) | 4× | Moderate | Edge, memory-constrained |

### Orchestration

**Kubernetes + GPU Operator:**
- GPU Operator automates driver, CUDA, device plugin, DCGM exporter, MIG manager deployment
- Use MIG (Multi-Instance GPU) on A100, H100/H200 or Blackwell datacentre GPUs for inference workloads needing GPU sharing
- Time-slicing: lower isolation, higher density. MIG: hardware isolation, defined SLAs.
- Network Operator for RDMA/SR-IOV provisioning on Kubernetes
- Multi-node training on Kubernetes: plain Jobs have no gang scheduling, so partial starts hang rank 0.
  Add Volcano or Kueue on shared clusters; Kubeflow PyTorchJob for elastic restart. Indexed Jobs need
  Kubernetes 1.28+. Detail in nvidia-agent-skills.md section 3.

**Slurm:**
- Standard for HPC-style training clusters
- GRES for GPU resource accounting
- Pyxis + Enroot for container support
- Use with Slurm REST API for programmatic job submission
- Megatron-LM `CUDA_DEVICE_MAX_CONNECTIONS` differs by GPU generation and FSDP use; see
  nvidia-agent-skills.md section 3 before writing delivery runbooks.

**Ray:**
- Distributed Python framework for training and inference
- Ray Train: wraps PyTorch/Hugging Face for distributed training
- Ray Serve: model serving with autoscaling
- Use when workloads are heterogeneous or dynamic (not fixed HPC jobs)

### Observability

| Tool | Purpose |
|------|---------|
| DCGM (Data Center GPU Manager) | GPU health, utilisation, temperature, NVLink errors |
| DCGM Exporter | Prometheus metrics from DCGM |
| nvidia-smi | Node-level GPU telemetry |
| UFM | InfiniBand fabric health and telemetry |
| Grafana + Prometheus | Dashboards: GPU util, memory, temp, fabric BW |
| NVSM (Node Systems Manager) | DGX-specific hardware monitoring |

**Key metrics to monitor:** GPU utilisation (target >85% during training), GPU memory utilisation, NVLink bandwidth, IB port errors, storage I/O latency/throughput, job queue depth, checkpoint write latency.


## Reference Architectures

### DGX SuperPOD (NVIDIA Reference)

- **Compute:** 32× DGX H100 (256× H100 SXM5)
- **Interconnect:** NDR 400 InfiniBand, rail-optimised topology, SHARP enabled
- **Storage:** VAST or WekaFS, GDS-connected. Size per SU from NVIDIA's Standard (40 GB/s read, 20 GB/s write) or Enhanced (125 / 62 GB/s) guideline, then check against derived checkpoint numbers
- **Management:** Base Command Manager, UFM, DCGM
- **Use case:** LLM pre-training at scale (70B–405B+ parameter models)

### Inference Cluster (NVIDIA AI Enterprise)

- **Compute:** 4–8× DGX H100 or H200
- **Interconnect:** NDR or HDR IB (smaller cluster, may use RoCE)
- **Storage:** VAST or NetApp for model artefacts, NVMe local for KV cache
- **Software:** NIM + Triton + TensorRT-LLM, Kubernetes + GPU Operator
- **Use case:** Multi-model inference serving, RAG retrieval, agentic AI

### Fine-tuning Cluster

- **Compute:** 8–32× H100 SXM5 (1–4 DGX nodes)
- **Interconnect:** NVLink within node, HDR/NDR IB cross-node
- **Storage:** GDS-compatible parallel FS. Size from checkpoint write and restore (see Storage Throughput Targets). A 70B full fine-tune checkpoint is ~1 TB; a LoRA adapter checkpoint is small, so a LoRA-only cluster needs far less
- **Software:** Megatron-LM or Hugging Face + FSDP, Slurm or Kubernetes
- **Use case:** SFT, RLHF, domain adaptation


## Power, Cooling, and Facility Requirements

Critical for pre-sales — clients need this before they can approve a purchase. Get it wrong and the cluster arrives with nowhere to go.

### Power Draw (per node)

| System | TDP | Notes |
|--------|-----|-------|
| GB200 NVL72 (per rack) | 125–135 kW operating | Supermicro datasheet: 8× 33 kW power shelves (132 kW). Liquid-cooled. Other OEMs quote 120–130 kW; use the chosen OEM's figure |
| GB300 NVL72 (per rack) | 135 kW TDP, up to 155 kW peak | Lenovo product guide. Hybrid cooling, ~90% of heat to liquid, ~10% to air. HPE is reported (secondary source) to quote 132 kW nominal and a 192 kW busway: size the feed for peak, not TDP [re-verify with OEM] |
| DGX B300 | 14.5 kW (15 kW system max) | 8× B300; 12× 3.2 kW PSUs (DGX B300 user guide) |
| DGX B200 | 14.3 kW max | 8× B200, 6× 3.3 kW PSUs (5+1) |
| DGX H100 | 10.2 kW | 8× H100 SXM5 |
| DGX A100 | 6.5 kW | 8× A100 SXM4 |
| HGX H100 (8-GPU baseboard) | 8–10 kW | OEM-dependent |
| Single H100 SXM5 | 700 W | GPU only |
| Single A100 SXM4 | 400 W | GPU only |

**Full rack estimate:** 10–20 DGX nodes per rack = 100–200 kW/rack. Standard datacenter racks handle 10–20 kW. High-density AI racks require 30–100 kW/rack with direct liquid cooling. Always confirm power circuit capacity with the facilities team early.

**Power delivery:** Require redundant PDUs (A+B feeds), 3-phase power, and UPS coverage. DGX nodes require 200–240V feeds.

### Cooling

| Method | Capacity | Use case |
|--------|----------|----------|
| Air cooling (CRAC/CRAH) | Up to ~20 kW/rack | Standard DC, lower density |
| Rear-door heat exchanger | Up to ~40 kW/rack | Retrofit for higher density |
| Direct Liquid Cooling (DLC) | 40–100+ kW/rack | DGX H100, high-density AI |
| Immersion cooling | 100+ kW/rack | Extreme density, specialist |

DGX H100 supports DLC. Most enterprise datacenters are not DLC-ready — this is a facility gap that blocks deployment. Flag it in discovery.

**PUE target:** AI datacentres typically run PUE 1.2–1.5. Factor into total energy cost calculations for client business case.

### Facility Checklist for Pre-Sales Discovery

- Available power (kW) per rack and total for cluster footprint
- Power redundancy (A+B feeds, UPS)
- Cooling type and max rack density supported
- Floor loading (DGX H100 = ~130 kg per node; DGX B200 = up to 142.4 kg per node; NVL72 racks are far heavier: DGX GB200 NVL72 reported at ~1.36 t [secondary source, re-verify]; no official GB300 NVL72 total found, but Lenovo's parts alone (18 compute trays × 29 kg, 9 switch trays × 17 kg, 185 kg rack frame) pass 860 kg before power shelves, CDU, busbar and coolant. Get the OEM's installed weight and point load)
- Network cabling: InfiniBand uses MPO/MTP fibre. Confirm cable runs and patch panel capacity.
- Physical security and access controls (relevant for regulated clients)
- Lead time for facility upgrades if gaps found


## GPU vs CPU Architecture

Useful for client conversations where buyers need to understand why GPU infrastructure is required.

| Aspect | CPU | GPU |
|--------|-----|-----|
| Core count | 8–128 cores | 1,000s–10,000s of CUDA cores |
| Design | Optimised for sequential, low-latency tasks | Optimised for massively parallel computation |
| Memory | Large, general-purpose (DDR5, up to TBs) | High-bandwidth, smaller pool (HBM, 80–141 GB) |
| Clock speed | 3–5 GHz | 1–2 GHz |
| Strength | Complex logic, branching, OS tasks | Matrix multiplication, tensor operations |
| LLM relevance | Tokenisation, preprocessing, orchestration | All forward/backward passes, attention computation |

**The practical answer for clients:** LLM training and inference are dominated by large matrix multiplications. GPUs execute these thousands of times faster than CPUs. A CPU cluster cannot practically train a 70B model in any commercially viable timeframe.

**When CPUs still matter in an AI cluster:** Data preprocessing pipelines, tokenisation at scale, orchestration layers, embedding preprocessing. A balanced cluster includes sufficient CPU cores for these tasks — typically handled by the host CPUs within DGX nodes or separate CPU servers in the management plane.


## DPU (Data Processing Unit)

The DPU is the third pillar alongside CPU and GPU in modern AI datacentres. NVIDIA BlueField is the primary DPU in the NVIDIA stack.

### What a DPU does

Offloads network, storage, and security processing from the CPU, freeing CPU cores for AI workload tasks and improving overall cluster efficiency.

| Function | Without DPU | With DPU (BlueField) |
|----------|------------|---------------------|
| Network processing | CPU handles packet processing | DPU handles it, CPU freed |
| Storage (NVMe-oF) | CPU manages storage I/O | DPU offloads storage traffic |
| Security (encryption, firewall) | CPU overhead | DPU handles in hardware |
| Telemetry | Software-based, CPU cost | DPU streams hardware telemetry |

### BlueField generations

| Generation | Interface | Key capability |
|------------|-----------|---------------|
| BlueField-2 | 25/100 GbE or HDR IB | Network + storage offload |
| BlueField-3 | 400 GbE or NDR IB | Full security isolation, DOCA platform |

### DOCA (Data Centre Infrastructure on a Chip Architecture)

NVIDIA's software framework for programming BlueField DPUs. Provides APIs for network services, storage, security, and telemetry. Relevant when proposing zero-trust network segmentation or high-density multi-tenant clusters.

### When to include DPUs in a proposal

- Multi-tenant clusters requiring strong isolation between teams
- Regulated environments needing network-level security enforcement
- High-density clusters where CPU overhead for networking is measurable
- Clients running NVMe-oF storage who want to offload the I/O path


## GPU Virtualisation

Relevant when clients need to share GPU resources across multiple workloads or teams without dedicating full physical GPUs.

### MIG (Multi-Instance GPU)

Hardware-level GPU partitioning. Each MIG instance has dedicated memory, compute, and bandwidth — full isolation with defined SLAs.

**Supported GPUs** (NVIDIA MIG User Guide, 2026-11-04): up to 7 instances on A100, H100, H20,
H200, B200, GB200, B300 and GB300 (DGX Station); 4 on A30 and RTX PRO 6000 Blackwell; 2 on RTX PRO
5000/4500 Blackwell. B200 needs driver R570 (≥ 570.133.20) or later. MIG is also supported on the
DGX, DGX Station and HGX systems that carry these GPUs.

**Datacentre MIG profiles** (same guide). The slice pattern is the same on every generation; only
the memory per slice changes:

| Slice | H100 80 GB | H200 141 GB | B200 180 GB | GB200 186 GB | B300 288 GB | Instances |
|---|---|---|---|---|---|---|
| 1g (1/8 memory) | 1g.10gb | 1g.18gb | 1g.23gb | 1g.23gb | 1g.34gb | 7 |
| 1g (2/8 memory) | 1g.20gb | 1g.35gb | 1g.45gb | 1g.47gb | 1g.67gb | 4 |
| 2g | 2g.20gb | 2g.35gb | 2g.45gb | 2g.47gb | 2g.67gb | 3 |
| 3g | 3g.40gb | 3g.71gb | 3g.90gb | 3g.93gb | 3g.135gb | 2 |
| 4g | 4g.40gb | 4g.71gb | 4g.90gb | 4g.93gb | 4g.135gb | 1 |
| 7g (full GPU) | 7g.80gb | 7g.141gb | 7g.180gb | 7g.186gb | 7g.269gb | 1 |

Each generation also offers one `1g.*+me` profile with media extensions. Use the per-slice memory
in the Sizing trace. Example: an 80 GB model-plus-KV-cache footprint fits a 3g.90gb slice on B200
(two per GPU), but on H200 the 3g and 4g slices are both 71 GB, so it needs the full 7g.141gb. Read profile names from `nvidia-smi mig -lgip` on the target
system before they go into a design.

**When to use MIG:** Inference clusters serving multiple teams or models. Kubernetes GPU Operator manages MIG profiles dynamically. Not suitable for training — training jobs need full GPU memory.

### vGPU (Virtual GPU)

Software-level GPU sharing via hypervisor. Multiple VMs share a physical GPU. Lower isolation than MIG, higher flexibility.

**NVIDIA vGPU editions:**

| Edition | Use case |
|---------|----------|
| vPC | Virtual desktops, light compute |
| vCS | GPU-accelerated virtualised compute |
| vWS | Professional visualisation |
| vApps | Application streaming |

**Bare metal vs virtualised trade-offs:**

| Aspect | Bare metal | Virtualised (vGPU/MIG) |
|--------|-----------|----------------------|
| Performance | Maximum | 5–15% overhead (vGPU), near-zero (MIG) |
| Flexibility | Low — one workload per GPU | High — multiple workloads per GPU |
| Isolation | Physical | Hardware (MIG) or software (vGPU) |
| Cost efficiency | Low utilisation risk | Higher utilisation |
| Use case | Training, latency-critical inference | Inference serving, shared dev environments |


## On-Premises vs Cloud

Clients ask this in almost every discovery. Have a structured answer.

| Factor | On-Premises | Cloud (AWS, Azure, GCP) |
|--------|------------|------------------------|
| Cost model | CapEx, 3–5 year depreciation | OpEx, per-hour consumption |
| GPU availability | Purchase lead times (verify per quote, see Generation Status) | On-demand (when available) |
| Data sovereignty | Full control | Depends on region and contract |
| Customisation | Full stack control | Limited to provider offerings |
| Scale speed | Weeks to months | Minutes to hours |
| Networking | Full InfiniBand control | Provider-managed (EFA on AWS, etc.) |
| Storage | VAST/WekaFS/Lustre | S3, EFS, FSx — vendor-constrained |
| Long-term cost | Lower at sustained utilisation | Higher at sustained utilisation |
| Best for | Sustained, predictable workloads | Burst, experimentation, variable demand |

**Hybrid pattern:** On-prem for sustained training and baseline inference. Cloud burst for demand spikes and experimentation. Requires data pipeline design to move datasets between environments without becoming a bottleneck.

**Regulated clients:** On-prem or private cloud is often mandatory for data sovereignty. Flag this early — it removes cloud from the conversation and simplifies the decision.


## Pre-Sales Sizing Workflow

Use this sequence for proposals and discovery.

1. **Workload intake:** Model size (parameters), training or inference, sequence length, batch size, throughput SLA, latency SLA, dataset size, checkpoint frequency.
2. **GPU memory sizing:** Apply model memory formula. Add parallelism overhead. Select GPU type.
   For inference with a throughput or latency SLA, follow with an AISim run per candidate GPU type
   for the count above the memory floor, labelled `[simulated]` (nvidia-agent-skills.md section 1).
3. **Cluster configuration:** Calculate node count. Define parallelism strategy. Specify DGX system generation.
4. **Interconnect spec:** Select IB generation and topology based on node count and training/inference split. Enable SHARP for training.
5. **Storage spec:** Calculate checkpoint size and frequency → write throughput target. Calculate dataset size and access pattern → read throughput target. Select storage platform. Confirm GDS compatibility.
6. **Software stack:** Confirm orchestration (Kubernetes vs Slurm). Select inference stack if applicable (NIM, Triton, vLLM). Define observability (DCGM, Prometheus, Grafana).
7. **BOM structure:** Compute (DGX nodes), interconnect (IB switches, HCAs, cables), storage (controllers, drives, network), management (UFM, BCM), software (NVIDIA AI Enterprise licence if applicable).
8. **Risk register:** Include: simulated-only throughput figures until the POC benchmark runs, GPU supply lead times, IB cabling complexity, GDS driver version dependencies, storage vendor certification against NVIDIA stack, network tuning complexity (SHARP, NCCL).


## Common Sizing Traps

- **Under-specifying checkpoint I/O.** Synchronous checkpoint writes stall training. Size storage to checkpoint write and restore speed, using the full checkpoint (~14 bytes/param including optimizer state), not the weights alone.
- **Over-specifying dataset read.** Text LLM training reads megabytes per second, not gigabytes per GPU. Flat per-GPU read targets inflate storage BOMs. Derive read from tokens/sec, and reserve high read specs for multimodal.
- **Ignoring KV cache memory for inference.** Long context or high concurrency inflates GPU memory requirements dramatically. Size for peak concurrent sessions, not average.
- **Choosing RoCE without DCB.** RoCE without Priority Flow Control causes packet loss and severe performance degradation. If recommending RoCE, require DCB-compliant switching and DCQCN.
- **Mixing GPU generations in a training cluster.** NCCL communication speed is gated by the slowest GPU. Never mix A100 and H100 in the same training job.
- **Omitting NVLink topology.** PCIe-connected GPUs (H100 PCIe vs SXM) have 7× lower intra-node bandwidth. Tensor parallelism on PCIe nodes kills training throughput.
- **Over-provisioning for inference.** Inference clusters benefit from quantisation (FP8, INT8) and batching (continuous batching in TensorRT-LLM). Right-size after profiling, not upfront.
- **Quoting a mean-latency simulation against a P99 SLA.** AISim checks aggregate means. A client tail-latency SLA needs a measured benchmark with percentiles.


## Training Workload Sizing (Deep)

The sizing workflow covers GPU memory. Training sizing goes further, covering FLOPs, throughput, and time-to-train, which are the numbers clients actually need to make a purchase decision.

### FLOPs estimation

Training a transformer model requires approximately 6 × N × D floating point operations, where N is parameter count and D is the number of training tokens.

```
Training FLOPs = 6 × N × D
N = model parameters (e.g. 70 × 10^9)
D = training tokens (e.g. 1.4 × 10^12 for Llama 2 70B)

Example: 6 × 70B × 1.4T = 5.88 × 10^23 FLOPs
```

### GPU throughput and MFU

MFU (Model FLOPS Utilisation) is the fraction of peak theoretical GPU FLOPS actually used during training. Real clusters achieve 35-55% MFU. 50% is a reasonable planning assumption for well-tuned distributed training.

```
H100 SXM5 peak BF16 FLOPS = 989 TFLOPS (= 989 × 10^12 FLOPS/sec)
Effective throughput at 50% MFU = 494 TFLOPS per GPU

Tokens per second per GPU ≈ (Effective TFLOPS × 10^12) / (6 × N)
For 70B: (494 × 10^12) / (6 × 70 × 10^9) = ~1,176 tokens/sec/GPU
```

### Time-to-train estimation

```
Training time (seconds) = Training FLOPs / (Total GPU FLOPS × MFU)
Total GPU FLOPS = GPU count × peak FLOPS per GPU

Example: Llama 2 70B on 256× H100
= 5.88 × 10^23 / (256 × 989 × 10^12 × 0.50)
= 5.88 × 10^23 / 1.266 × 10^17
≈ 4.6 × 10^6 seconds ≈ 53 days
```

Use this to anchor the cluster sizing conversation: "To train a 70B model in 30 days instead of 53, you need roughly 2× the GPU count."

For Blackwell, swap the peak FLOPS constant from Generation Status (~2.25 PF dense BF16 per B200, Medium confidence) or use FP8 if the client's training stack supports it. Do not quote sparse figures as training throughput.

### Batch size and gradient accumulation

Effective batch size = micro batch size × gradient accumulation steps × data parallel degree × number of nodes.

Gradient accumulation lets a smaller GPU cluster simulate a larger batch size by accumulating gradients over multiple forward passes before updating weights. No additional GPU memory required for accumulation steps.

```
Target global batch size: 1M-4M tokens (standard for LLM training)
Per-GPU micro batch size: 1-8 sequences (constrained by GPU memory)

Example: 4M token global batch, 2048 token sequences, 32 GPUs
= 4M / 2048 / 32 = 61 sequences per GPU
If micro batch = 4: gradient accumulation steps = ceil(61/4) = 16
```

### Multi-node scaling efficiency

Ideal scaling is linear: 2× GPUs = 2× throughput. Real clusters scale at 80-95% efficiency due to communication overhead.

| Node count | Expected scaling efficiency | Primary bottleneck |
|---|---|---|
| 1 node (8 GPUs) | ~98% | NVLink, minimal overhead |
| 4 nodes (32 GPUs) | ~92-95% | IB AllReduce latency |
| 16 nodes (128 GPUs) | ~85-90% | IB fabric congestion at scale |
| 32 nodes (256 GPUs) | ~80-88% | Network topology, SHARP tuning |

SHARP (in-network AllReduce) recovers 5-10% scaling efficiency at 32+ nodes. Always enable on NDR fabric for training clusters of this size.

### Training sizing output for a proposal

State these five numbers:
1. **GPU count and type** — e.g. 256× H100 SXM5 across 32 DGX H100 nodes
2. **Estimated training time** — e.g. 53 days at 50% MFU
3. **Peak throughput** — e.g. 300K tokens/sec (verified against MFU assumption)
4. **Checkpoint frequency and storage write requirement** — e.g. every 30 min, ~0.98 TB/checkpoint (14 bytes/param), requires ~8 GB/s aggregate write for a synchronous checkpoint within a 2-minute stall, or ~0.54 GB/s sustained with async checkpointing; ~3.3 GB/s aggregate read to restore in 5 minutes
5. **Scaling assumption** — e.g. 88% efficiency at 256 GPUs with NDR + SHARP


## BOM Framework

A BOM for a GPU cluster covers five categories. Every proposal must address all five — missing one causes scope gaps that surface in delivery.

### BOM categories

| Category | Line items | Notes |
|---|---|---|
| Compute | DGX/HGX nodes, CPUs for management plane | DGX nodes include GPUs, NVSwitch, NVLink — do not spec GPUs separately |
| Interconnect | IB switches, HCAs, cables, transceiver modules | Spec switch count based on node count and topology |
| Storage | Storage controllers/heads, NVMe drives or all-flash arrays, storage networking | Include GDS-compatible storage networking |
| Management | Out-of-band management switches, BMC/iDRAC, UFM server, BCM server | Often underspecced in first-pass BOMs |
| Software | NVIDIA AI Enterprise licence, OS, management software | NAIE bundles NIM, Triton, Base Command Manager, DCGM, support |

### Example BOM: 4-node DGX H100 cluster (32 GPUs)

Hopper worked example. The five-category structure applies to any generation; the line items, NICs (ConnectX-8 on B300), switches (Quantum-X800 for XDR) and lead times change.

| Item | Qty | Category | Lead time |
|---|---|---|---|
| DGX H100 (8× H100 SXM5, 640GB) | 4 | Compute | 12-20 weeks |
| NVIDIA ConnectX-7 NDR 400Gb/s HCA (2-port) | 8 | Interconnect | 8-12 weeks |
| Quantum-2 NDR 400 InfiniBand switch (40-port) | 2 | Interconnect | 8-12 weeks |
| MPO-12 fibre cables (3m) | 64 | Interconnect | 2-4 weeks |
| VAST Data E-Series all-flash node (2× for HA) | 2 | Storage | 6-12 weeks |
| 1GbE management switch (48-port) | 1 | Management | 2-4 weeks |
| NVIDIA UFM Enterprise (fabric management) | 1 | Management | License — 1 week |
| NVIDIA AI Enterprise (per DGX, 1-year) | 4 | Software | License — 1 week |

**Lead time note:** The lead times in this table are illustrative for a Hopper-era build and are not current quotes. See Generation Status for the latest verified position. Get a dated distributor quote for every line before the timeline goes to the client, and plan backwards from the training start date with facility readiness (power, liquid cooling) as a parallel critical path.

### BOM structure rules

- Spec IB switches with 20-30% port headroom for future expansion. Buying a larger switch now is cheaper than adding a second switch tier later.
- Always include cables in the BOM. Cables are consistently underspecced and arrive last — they are the most common reason a cluster cannot be cabled on delivery day.
- Include UFM and BCM in every InfiniBand deployment. Without UFM, fabric management is manual and error-prone. Without BCM, DGX cluster management is command-line only.
- Software licences have short lead times but require purchase order processing — include them in the BOM with the same approval process as hardware.

### Pricing guidance for proposals

- Use vendor list price for initial sizing, note that street price and contract pricing apply
- For H100-based hardware: expect 5-15% discount off list for mid-market deals, 15-25% for volume/enterprise contracts [unverified]
- NVIDIA AI Enterprise licensing adds $50-150K/year per cluster depending on node count and support tier [unverified]
- Always caveat: "Pricing subject to current market conditions and vendor lead times. Final pricing confirmed at order stage."


## Hardware TCO Model

Use this when a client is comparing on-prem GPU infrastructure against cloud GPU instances. Which side wins depends on current prices, utilisation, hardware life and constraints such as sovereignty; work it out with the break-even formulas below rather than assuming.

### 3-year TCO model (4-node DGX H100 cluster, 32 GPUs)

Hopper worked example. Prices and cloud rates below are unverified planning figures; re-price from current quotes before any client use.

**CapEx (one-time)**

| Item | Estimated cost |
|---|---|
| 4× DGX H100 | £2.8M - £3.4M |
| Interconnect (IB switches, HCAs, cables) | £120K - £180K |
| Storage (VAST 2-node HA) | £200K - £350K |
| Management infrastructure | £40K - £60K |
| Facility prep (power, cooling, cabling) | £50K - £150K |
| **Total CapEx** | **£3.2M - £4.1M** |

**OpEx (annual)**

| Item | Estimated annual cost |
|---|---|
| NVIDIA AI Enterprise licences | £80K - £150K |
| Power (4× DGX H100 at 10.2 kW max = 40.8 kW, £0.15/kWh, 8,760 h) | £54K at max draw |
| Cooling (assume 30% overhead on compute power) | £16K |
| Staffing (0.5 FTE infrastructure specialist) | £40K - £60K |
| Network/facilities overhead | £20K - £30K |
| **Total annual OpEx** | **£210K - £310K** |

Power uses node draw, not GPU TDP alone: 32 × 700 W = 22.4 kW leaves out CPUs, NICs, NVSwitch and
fans. Scale the £54K by measured average draw once known.

**3-year total on-prem:** £3.83M - £5.03M (CapEx + 3 × OpEx)

**Cloud equivalent (AWS p5.48xlarge = 8× H100, same 32 GPUs)**

Rates as of 2026 (AWS cut P5 prices ~44% in June 2025):

| Configuration | $/hr (4 instances) | 24/7 for 3 years (26,280 h) | Source |
|---|---|---|---|
| On-demand | $220.16 ($55.04 each) | $5.79M | Third-party tracker, AWS rates of 21 May 2026 [re-verify] |
| 3-year reserved | ~$99.08 (~$24.77 each) | ~$2.60M | Same tracker [re-verify] |
| Capacity Blocks (short reservations) | $191.03 ($47.757 each) | n/a: blocks, not 24/7 | AWS Capacity Blocks pricing page, read 2026-12-06 |

Convert to GBP at the day's rate in the client document. At ~0.79: on-demand ≈ £4.57M,
reserved ≈ £2.06M.

Blackwell reference points (AWS): p6-b200.48xlarge Capacity Block $113.67/hr ($14.21 per GPU),
p6-b300.48xlarge $129.17/hr ($16.15 per GPU), AWS page read 2026-12-06. Use these when the on-prem
side is Blackwell; do not compare Blackwell CapEx with H100 cloud rates.

### Break-even analysis

Use the formulas, not a remembered answer. Both sides move: cloud H100 rates fell ~44% in 2025,
and the CapEx figures above are older planning numbers.

- **Versus reserved cloud.** A reserved commitment is paid 24/7 whatever the utilisation, so it
  does not scale down. Compare on-prem total cost over the hardware life with reserved cost over
  the same life. With the figures above: on-prem £3.83M–£5.03M over 3 years vs reserved ≈ £2.06M.
  On cost alone, on-prem does not break even within 3 years, and still not over a 5-year life
  (≈ £4.25M–£5.65M vs ≈ £3.43M at today's reserved rate).
- **Versus on-demand cloud.** On-demand scales with use. Break-even utilisation = on-prem cost over
  the period ÷ on-demand cost at 100% for the same period. Here: £3.83M ÷ £4.57M ≈ 84% at the low
  end of on-prem cost; at the high end (£5.03M) on-prem never breaks even within 3 years.
- **Months to break even** (24/7): CapEx ÷ (monthly cloud cost − monthly on-prem OpEx). Against
  on-demand (£127K/month): 29 months (£3.2M CapEx, £18K/month OpEx) to 41 months (£4.1M, £26K).
  Against reserved (£57K/month): about 7 to 11 years, beyond the hardware life.

These results invert the earlier "on-prem wins at 18–24 months" claim, which compared against
pre-cut prices and scaled reserved cost by utilisation. Re-price both sides before any client use.

**Framing for clients:**

"On cost alone, reserved cloud capacity is hard to beat for H100-class hardware at today's rates.
On-prem earns its place when data sovereignty or classification rules out cloud, when capacity must
be guaranteed, when the hardware runs well past three years at high utilisation, or when quoted
CapEx comes in well below these planning figures. We model both sides from current quotes before
recommending either."

### Additional factors that shift the TCO

- **Data sovereignty:** Regulated clients cannot use cloud regardless of cost. On-prem TCO is not a debate, it is a compliance requirement.
- **Network egress:** Large datasets moving to cloud incur egress costs that rarely appear in first-pass cloud TCO models. 10TB of training data moved 12× per year = significant cost.
- **GPU availability:** H100 and H200 cloud instances are capacity-constrained. Reserved instances require 1-3 year commitments. On-prem removes availability risk.
- **Depreciation:** CapEx hardware depreciates over 3-5 years, creating a tax benefit. Factor into CFO-level business case.
- **Residual value:** H100 hardware retains value. A 3-year-old DGX H100 still has market value, reducing effective 3-year cost.

## Reference Files

- `references/storage-vast.md` — VAST Data architecture, positioning, objections
- `references/multi-vendor-platforms.md` — AMD Instinct, Intel Gaudi 3, rail-optimised vs fat-tree, SONiC RoCEv2
- `references/on-prem-hybrid.md` — Sovereign and air-gapped deployment, DGX vs HGX
- `references/cuda-programming.md` — CUDA and performance diagnostics
