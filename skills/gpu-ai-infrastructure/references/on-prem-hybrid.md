
# On-Premises and Hybrid AI Architecture

On-prem AI is not a fallback for clients who can't afford cloud. It is the correct architecture for clients with data residency mandates, classification requirements, sovereign control obligations, or air-gap constraints. Position it as the right answer for the right problem.


## Deployment Spectrum

Choose the model before choosing the hardware or software stack.

| Model | Data control | Cloud dependency | Latency | Cost model | Typical client |
|---|---|---|---|---|---|
| Air-gapped on-prem | Complete | None | Lowest | High CapEx | Government, defence, critical national infrastructure |
| Private sovereign cloud | Complete | Infrastructure only | Low | CapEx or OpEx | Financial services, regulated NHS, OFFICIAL SENSITIVE |
| Hybrid (on-prem + cloud) | Split by classification | Partial | Mixed | Mixed | Enterprise with mixed data tiers |
| Private cloud (hosted) | Contractual | Managed service | Low-medium | OpEx | Mid-market, risk-averse enterprise |
| Public cloud (managed) | Shared responsibility | Full | Variable | Pure OpEx | Default for unregulated workloads |


## Hardware Reference: NVIDIA DGX and HGX

### DGX Systems (turnkey, fully integrated)

| System | GPUs | GPU Memory | Interconnect | Use case |
|---|---|---|---|---|
| DGX H100 | 8x H100 SXM5 80GB | 640GB HBM3 | NVLink 4.0 + NVSwitch | Inference + fine-tuning, single node |
| DGX H200 | 8x H200 SXM5 141GB | 1.1TB HBM3e | NVLink 4.0 + NVSwitch | Large model inference, extended context |
| DGX B200 | 8x B200 SXM6 192GB | 1.5TB HBM3e | NVLink 5.0 + NVSwitch | 400B+ model inference, training |
| DGX SuperPOD | 32-256+ DGX nodes | Scales linearly | InfiniBand HDR/NDR | Enterprise AI factory, multi-tenant |

### HGX Systems (OEM-integrated, data centre grade)

HGX baseboard slots into standard 1U/2U/4U server chassis. Customer chooses CPU, storage, networking. Lower CapEx than DGX for equivalent GPU count; higher integration effort.

### Sizing for inference (70B model, fp16)

- Model weights: 70B × 2 bytes = ~140GB
- KV cache (context-dependent): add 20-40GB per concurrent user at 8K context
- Minimum GPU memory: 1x H200 (141GB) for single-user, 2x H100 (160GB total) for light concurrent load
- Production recommendation: 2x H200 for 70B at reasonable concurrency with headroom

### Sizing for inference (8B model, fp16)

- Model weights: ~16GB
- Fits comfortably on 1x A100 40GB or 1x H100 80GB with significant KV cache headroom
- Haiku-class capability from open-weight model on a single A100


## Open-Weight Model Selection

Match model to capability requirement and hardware constraint.

| Model family | Size range | Capability tier | Licence | On-prem fit |
|---|---|---|---|---|
| Llama 3.1 / 3.3 | 8B, 70B, 405B | Sonnet-class (70B), Haiku-class (8B) | Meta community licence | Strong — widely validated |
| Mistral / Mixtral | 7B, 8x7B, 8x22B | Haiku to Sonnet class | Apache 2.0 | Strong — permissive licence |
| Qwen 2.5 | 7B, 14B, 32B, 72B | Competitive at 72B | Apache 2.0 | Strong — multilingual |
| Phi-4 | 14B | Haiku+ class | MIT | Strong — small footprint |
| Falcon | 7B, 40B, 180B | Mixed results | TII licence | Moderate |
| Command R+ (Cohere) | 104B | RAG-optimised | Commercial | Strong for RAG-specific |

**Selection principle:** Match the smallest model that meets the accuracy threshold for the specific task, verified on a domain-specific eval, not a generic benchmark.


## Inference Server Comparison

| Server | Best for | Strengths | Weaknesses |
|---|---|---|---|
| vLLM | General inference, PagedAttention | Highest throughput, wide model support, active community | Memory overhead higher than Triton for some workloads |
| NVIDIA Triton | Production serving, multi-model | Enterprise support, multi-framework, NVIDIA native | Higher setup complexity |
| NVIDIA NIM | Turnkey enterprise, NVIDIA AI Enterprise | Optimised for NVIDIA hardware, support contract available | Licence cost, NVIDIA stack dependency |
| Ollama | Developer, single-user, local | Easiest setup, CPU fallback | Not production-grade at scale |
| llama.cpp | Edge, CPU inference | Runs without GPU | Throughput ceiling |

**Production recommendation:** vLLM for greenfield, NIM when client has NVIDIA AI Enterprise contract, Triton when multi-model serving or existing NVIDIA infrastructure.


## Kubernetes GPU Operator Setup

Required components for GPU-accelerated inference on Kubernetes:

```yaml
# 1. NVIDIA GPU Operator (installs drivers, container toolkit, device plugin)
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update
helm install gpu-operator nvidia/gpu-operator \
  --namespace gpu-operator \
  --create-namespace \
  --set driver.enabled=true \
  --set toolkit.enabled=true

# 2. Verify GPU nodes are visible
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.capacity."nvidia\.com/gpu"

# 3. vLLM deployment (70B model, 2x H100)
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-llama-70b
spec:
  replicas: 1
  template:
    spec:
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        args:
          - "--model"
          - "meta-llama/Llama-3.1-70B-Instruct"
          - "--tensor-parallel-size"
          - "2"
          - "--max-model-len"
          - "32768"
          - "--gpu-memory-utilization"
          - "0.90"
        resources:
          limits:
            nvidia.com/gpu: "2"
```


## Network Architecture Patterns

### Air-gapped (no external connectivity)

```
[User endpoint] → [Internal LB] → [Inference cluster] → [Local model store]
                                         ↓
                               [Air-gap boundary — no route to internet]
                                         ↓
                               [Local auth (AD/LDAP)]
                               [Local logging (Splunk/Elastic)]
                               [Local model registry (Harbor/Artifactory)]
```

Model artefacts must be transferred via approved secure media (encrypted USB, SFTP across one-way data diode). No pull from HuggingFace or NGC at runtime.

### Hybrid (on-prem inference + cloud orchestration)

```
[Cloud orchestrator — Bedrock/Lambda] → [Private Link / VPN] → [On-prem inference endpoint]
         ↓                                                               ↓
[Unclassified workloads → cloud LLM]                     [Classified workloads → on-prem LLM]
```

Routing decision at the orchestrator layer based on data classification tag. Classified content never leaves the private network. Unclassified content routes to cloud for cost and scalability.

### Private sovereign cloud

Hosted infrastructure (Equinix, BT Radianz, AWS GovCloud, NVIDIA DGX Cloud Private) with contractual data sovereignty guarantees. Managed service model removes hardware ops burden while maintaining data control.


## Client Positioning Scripts

### For government / defence clients

"The question is not whether to use AI — it is whether your AI architecture respects your classification obligations from day one. Every cloud-first AI deployment requires you to validate that the inference provider's data handling satisfies your classification framework. On-prem or sovereign cloud removes that dependency entirely. The model never leaves your network. The inference endpoint is yours. The audit log is yours. That is not a technical preference — it is the architecture that matches your legal obligations."

### For financial services clients

"FCA and PRA expectations on model risk (SS1/23) require you to demonstrate control over the models making or informing decisions. If your inference endpoint is a managed cloud API, your model risk team will ask what happens when that model is updated, deprecated, or repriced. On-prem inference pins the model version. You control the upgrade cycle. You own the audit trail. That is a different risk posture than cloud-managed inference, and your CRO will notice the difference."

### For mid-market clients considering on-prem

"On-prem AI makes sense when the data sensitivity or volume makes cloud per-token costs untenable at scale, or when a single data incident would cost more than the infrastructure. We run the numbers for your volume: monthly managed-inference spend at your token count against on-prem CapEx plus running costs. At modest volumes the cloud bill is too small to pay back hardware; the case for on-prem rests on volume, data control, or both."

Before using this script, compute the break-even: months = CapEx ÷ (monthly cloud token spend −
monthly on-prem OpEx). If the denominator is zero or negative, on-prem never pays back on cost.
Example: 10M tokens/day at $1–15 per million tokens is $300–$4,500 a month, far too little to pay
back an 8-GPU server. Token prices and hardware quotes come from the client's current price lists,
not this file. (An earlier version claimed an 18–24-month break-even at 10M tokens/day; the
arithmetic does not support it.)


## Key Risks to Surface Proactively

| Risk | Description | Mitigation |
|---|---|---|
| Model update lag | On-prem models don't self-update. Client may fall behind capability curve. | Define update cadence in architecture; automate model pull to local registry |
| Ops burden | GPU infrastructure requires specialist skills. | NVIDIA AI Enterprise support contract, or managed hosting |
| Evaluation gap | Generic benchmarks don't predict on-prem model accuracy for specific domains. | Domain-specific eval before commitment to hardware |
| Licence compliance | Open-weight licences vary. Commercial use requires validation. | Legal sign-off on model licence before production |
| Cold start latency | Models loaded from disk on first request. | Keep model warm in memory; pre-load at node startup |
| Quantisation trade-offs | INT4/INT8 quantisation reduces memory but degrades accuracy. | Eval accuracy at target quantisation before sizing hardware |
