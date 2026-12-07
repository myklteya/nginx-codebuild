
# Multi-Vendor AI Platform Architecture: AMD and Intel

**Last verified: 2026-12-07** (generation tables in A0 and B0, from AMD and Intel product pages plus
dated press). Re-verify after 2027-03-07, and re-verify every Medium or Low row before client use.
Sections A–F below the tables describe MI300X/MI325X-era and Gaudi 3 platforms; they were written
against H100 and carry no verification date of their own.

NVIDIA is the default. Use this file when a client asks for a multi-vendor comparison, has an existing AMD or Intel estate, or is pushing back on NVIDIA pricing/lead times and wants alternatives evaluated honestly.

## When to reach for AMD or Intel instead of NVIDIA

- Client has committed OCP-compliant data centre infrastructure and wants to stay within that ecosystem (AMD).
- Model fits in a single card's HBM at higher capacity, avoiding sharding complexity. Check the comparison generation: MI355X (288 GB) beats B200 (180 GB) and matches B300 (288 GB); MI455X (432 GB) beats Vera Rubin (288 GB, preliminary). Gaudi 3 (128 GB) and MI300X/MI325X (192/256 GB) beat H100 (80 GB) only, not B200 or B300.
- Client is licensing-cost sensitive and NVIDIA AI Enterprise's per-GPU/year licence is a sticking point (Intel's SynapseAI stack has no equivalent licence fee).
- Client explicitly asks for vendor diversification to reduce single-supplier lead-time risk.

Do not lead with AMD/Intel unprompted — NVIDIA's software maturity (CUDA, Triton, Nsight, NIM) is still the safer default recommendation. Position multi-vendor as a response to a stated constraint, not a proactive pitch.

---

## A0. AMD Instinct generations (verified 2026-12-07)

Compute figures are dense (no sparsity) unless marked. AMD quotes sparse peaks alongside dense; match
the basis to NVIDIA's before comparing.

| Part | Status | Memory | Bandwidth | Dense FP8 | Dense FP4 | Board power | Confidence / source |
|---|---|---|---|---|---|---|---|
| MI300X | Shipping since 2023 | 192 GB HBM3 | 5.3 TB/s [re-verify] | — | — | 750 W | Medium (power from secondary source) |
| MI325X | Shipping since Q4 2024 | 256 GB HBM3E | 6 TB/s | 2.6 PF | n/a | up to 1,000 W | High, AMD datasheet |
| MI350X | Launched 2025-06-12 | 288 GB HBM3E | 8 TB/s | 4.6 PF | 9.2 PF (MXFP4) | 1,000 W, air (passive OAM) | High, AMD product page |
| MI355X | Launched 2025-06-12 | 288 GB HBM3E | 8 TB/s | 5.0 PF | 10.1 PF (MXFP4) | 1,400 W; AMD lists passive and active cooling | High, AMD product page |
| MI455X (Helios rack) | First racks shipping late 2026; volume ramp into 2027 | 432 GB HBM4 | 23.3 TB/s | 20 PF | 40 PF | not published here | Specs High (AMD MI400 page); timing Medium (HPE, Dec 2026; AMD "volume 2H 2026") |
| MI450X | MI400 family, Helios option | not confirmed here | — | — | — | — | Low: check the AMD MI450X page |
| MI430X | Expected 2027 (sovereign AI / HPC) | 432 GB HBM4 | not confirmed here | — | — | — | Medium, AMD MI400 page |

**Helios rack (AMD reference, OCP Open Rack Wide, double-wide):** 72 × MI455X, EPYC "Venice" CPUs,
Pensando networking; 31 TB HBM4, 1.67 PB/s memory bandwidth, 1.4 EF FP8, 2.9 EF FP4 (MXFP4) per
rack; 3.6 TB/s scale-up bandwidth per GPU. Built from 4-GPU trays. AMD positions it against NVIDIA
Vera Rubin NVL72. Rack power and weight are not on AMD's page: get them from the OEM (HPE, Supermicro,
others) before facility discovery. A double-wide rack also changes floor layout; raise it in discovery.

**What changed since MI300X:** the memory lead over NVIDIA is now generation-dependent. MI355X vs B200
is 288 vs 180 GB; MI355X vs B300 is 288 vs 288 GB. MI355X runs at 1,400 W per card (press reports
its liquid-cooled configuration at 1.4–1.5 kW [re-verify]); MI350X at 1,000 W is AMD's passive,
air-cooled OAM. Get the OEM's cooling requirement for the chosen node and price the cooling, not
only the card.

## A. AMD Instinct Platform (MI300X / MI325X)

**Node design:** OCP Universal Baseboard (UBB 2.0) — e.g. Supermicro AS-8125GS-TNMR2, Lenovo SR685a V3. 8x MI300X/MI325X accelerators per node.

**Memory:** 192 GB HBM3 per card, 1.5 TB aggregate VRAM per node. This is the headline advantage — a 70B model (154 GB with activation overhead) fits on a single card without tensor-parallel sharding. Compare to H100 at 80 GB, which requires 2-card sharding for the same model.

**In-node interconnect:** 4th Gen AMD Infinity Fabric, 6 TB/s bisection bandwidth, bypasses PCIe entirely.

**Scale-out fabric:** Broadcom Thor2 (BCM957608) or AMD Pensando Pollara 400G NICs.

**Network sizing rule:** AMD's reference designs target a 1:1.16 subscription ratio (16% undersubscribed) at scale-out boundaries. Use this instead of NVIDIA's typical non-blocking fat-tree assumption when sizing AMD scale-out fabric.

**Software stack:** ROCm (this section was written for 6.x; check the current major version and its supported GPU list for the target part [re-verify]). Confirm ROCm version compatibility against the client's target framework (PyTorch ROCm support lags CUDA by roughly one release cycle — verify current state before committing to a timeline).

---

## B0. Intel data centre AI status (verified 2026-12-07)

| Product | Status | Memory | Confidence / source |
|---|---|---|---|
| Gaudi 3 (OAM HL-325L, PCIe HL-338, UBB HLB-325) | Shipping; still on Intel's product page (Oct 2026). Rack-scale reference designs announced at OCP 2025: up to 64 accelerators per liquid-cooled rack, 8.2 TB HBM | 128 GB HBM2e | High (Intel page), Medium (OCP rack figures via Phoronix) |
| Crescent Island (Xe3P, inference-only, air-cooled) | Intel stated customer sampling in 2H 2026; volume expected 2027. Reports in late 2026 conflict on whether sampling has started | 160 GB LPDDR5X at announcement; one later report says 480 GB | Medium (Intel newsroom, Oct 2025); later figures Low |
| Jaguar Shores (rack-scale, HBM4, Gaudi brand) | On roadmap; most sources say 2027 at the earliest | not published | Low |
| Falcon Shores | Cancelled as a product; internal use only | — | Medium |

**What this means for proposals:**
- Gaudi 3 is the only Intel accelerator a client can buy and deploy in volume today. It is widely
  reported to be the last standalone Gaudi part; plan for a successor platform change, not a
  drop-in upgrade.
- Driver risk: as of Linux 6.18 (late 2025) Gaudi 3 had no mainline kernel driver, and the Habana
  driver lost maintainers during 2025 (Phoronix). Check current driver and SynapseAI support status
  and Intel's support commitment term before proposing Gaudi 3 for a multi-year deployment.
- Crescent Island targets low-cost, air-cooled inference with LPDDR rather than HBM: lower
  bandwidth per GB than any HBM part. Size it only on measured throughput once samples exist.
- Compare Gaudi 3 against H100/H200-class parts. Against B200, B300 or MI355X it has less memory
  (128 vs 180–288 GB) and an older HBM generation.

## B. Intel Gaudi 3 Platform

**Silicon:** Two compute dies on an on-chip interposer. HL-338 PCIe card runs up to 600W; OAM mezzanine card runs up to 900W air-cooled, 1,200W liquid-cooled.

**Compute:** 64 programmable Tensor Processor Cores (TPCs, VLIW SIMD) plus 8 Matrix Multiplication Engines (256x256 MAC array).

**Memory:** 128 GB HBM2e (3.7 TB/s) plus 96 MB on-die SRAM (configurable as L3 or split into 4x 24 MB L2 slices).

**Scale-up fabric (unique to Gaudi):** 24x 200 Gbps RoCEv2 ports integrated on-die — no separate NIC required. In a standard HLS-3 8-card server, 21 ports form a passive non-blocking all-to-all mesh between the 8 OAM cards (3 ports to each of the other 7). This gives ~1,050 GB/s bidirectional scale-up bandwidth per card without in-node switch hardware — functionally Gaudi's answer to NVLink/NVSwitch, but Ethernet-native.

**Scale-out fabric:** Remaining 3 ports per card route to 6 on-board OSFP800 connectors (24x 200 Gbps ports per 8-card baseboard = 4.8 Tbps scale-out), connecting directly to standard Leaf/TOR Ethernet switches. No InfiniBand required anywhere in a Gaudi 3 cluster.

**Software stack:** SynapseAI. No NVIDIA AI Enterprise-equivalent licence fee — this is Intel's core commercial pitch. Verify current licensing terms at proposal time; "free" claims in vendor material should be confirmed against the current EULA, not assumed.

**Ecosystem gaps to disclose in any proposal:**
- No RAPIDS acceleration — data preprocessing stays CPU-bound.
- No native Triton Inference Server support — plan for SynapseAI's own serving path or a wrapper.
- No Nsight-equivalent — profiling uses SynapseAI Profiler and TensorBoard, less mature tooling.
- Custom CUDA kernels do not port — they require rewriting in TPC-C.

**Mitigation pattern for proposals:** hybrid infrastructure. Run stable, memory-intensive training and fine-tuning on Gaudi 3 or AMD (SynapseAI/ROCm), keep custom CUDA kernels or Triton-dependent inference serving on NVIDIA. State this explicitly rather than letting the ecosystem gap surface as a surprise during delivery.

---

## C. Cluster Scaling Reference (Gaudi 3 example)

Intel's reference design scales in segments of 8 nodes (SYS-822GA-NGR3 class, 8x Gaudi 3 each) across 3 racks in a 3-2-3 layout, chosen to keep 800 Gbps copper cable runs within spec.

Modular scale points as published in Intel reference material — **verify against current Intel documentation before quoting in a client proposal, these are not independently confirmed here:**

| GPUs | Nodes | Leaf switches | Spine switches |
|---|---|---|---|
| 2,048 | 256 | 48 | 24 |
| 4,096 | 512 | 96 | 48 |
| 8,192 | 1,024 | 192 | 96 |

**Power:** an 8-node segment can exceed 110kW peak draw. Liquid-cooled racks with DLC/CDUs run ~125kW/rack. Always spec N+1 redundancy on PDU and UPS. A 256-node (2,048-GPU) cluster needs a 3.5MW facility power envelope — this is a facilities conversation to have before hardware sizing, not after.

---

## D. Network Topology: Fat-Tree vs Rail-Optimised

Two structurally different ways to wire a GPU cluster's backside network. The choice affects collective-operation latency at scale.

```
  FAT TREE (terminates node on leaf)            RAIL-OPTIMISED (grouped by GPU rank)
         [Spine Switches]                              [Spine Switches]
          /     |      \                                /     |      \
    [Leaf 1] [Leaf 2] [Leaf 3]                    [Rail 1]  [Rail 2]  [Rail 3]
       |        |        |                           |         |         |
    [NIC 1]  [NIC 2]  [NIC 3]                     [NIC 1]   [NIC 1]   [NIC 1]
    +---+--------------+---+                     +---+---+ +---+---+ +---+---+
          Host Server 1                              Host 1    Host 2    Host 3
```

**Fat-tree:** every NIC on a host terminates on the same leaf switch. Flexible, handles any-to-any traffic, but collective operations cross leaf-to-spine-to-leaf as scale increases — this adds latency jitter at larger node counts.

**Rail-optimised:** NICs are grouped by GPU rank across hosts, not by host. NIC 1 from every server connects to Rail Switch 1, NIC 2 to Rail Switch 2, and so on — for a standard 8-GPU server, that's 8 independent physical rails. Ring-based collectives (AllReduce under tensor parallelism) resolve entirely at the local leaf tier, avoiding inter-switch congestion. This is the pattern DGX SuperPOD and Gaudi 3 HLS-3 both follow.

**When to specify which:** rail-optimised for training clusters where AllReduce dominates traffic (the common case). Fat-tree when workload traffic patterns are unpredictable or genuinely any-to-any (mixed inference + training on shared infrastructure).

---

## E. SONiC Switch Configuration for Lossless RoCEv2

For clients running Ethernet-based RDMA (RoCEv2) on open-standard switches (e.g. Supermicro SSE-T8164S/T8196 on Enterprise SONiC), rather than InfiniBand:

**DSCP-to-queue mapping:**
- DSCP 26 (data traffic) → traffic-class 3, priority-group 3, queue 3. Enforce no-drop and PFC priority 3.
- DSCP 48 (CNP/RDMA-ACK, congestion notification) → traffic-class 6, priority-group 7, queue 0, set as strict-priority.

**Example interface config:**

```text
interface Ethernet1/9/1
  mtu 9100
  speed 400000
  queue 3 wred-policy ROCE
  scheduler-policy ROCE
  qos-map dscp-tc ROCE
  qos-map tc-queue ROCE
  qos-map tc-pg ROCE
  qos-map pfc-priority-queue ROCE
  priority-flow-control priority 3
  priority-flow-control watchdog action drop
  priority-flow-control watchdog on detect-time 200
  priority-flow-control watchdog restore-time 400
```

Run `roce enable` on the switch first to establish default RoCE buffers and QoS baseline before applying interface-level overrides.

**When this matters:** any RoCEv2 deployment (AMD or Intel on-die fabric, or NVIDIA ConnectX on Ethernet rather than InfiniBand) needs PFC + ECN + a congestion algorithm configured explicitly. Lossless Ethernet does not work out of the box — this is the most commonly missed step in a first-pass network design and the most common cause of collective-operation stalls post-deployment.

---

## F. SLURM Topology Awareness (cross-vendor)

SLURM 23.11+ supports the `topology/block` plugin. Use it to schedule jobs at the rack/block level rather than by raw rank, keeping the nodes under a single leaf switch scheduled as one adjacent block. Reduces cross-switch traffic regardless of which vendor's silicon is underneath — applies equally to NVIDIA, AMD, and Gaudi 3 clusters.

---

## G. Cross-Vendor TCO — Framework, Not Numbers

Do not quote hard dollar figures for chip pricing, per-epoch training cost, or aggregate savings without a current, sourced quote. List prices and per-token/per-epoch benchmarks move too fast and vary too much by deal size to hold as skill content. Use this structure instead, and fill in current numbers at proposal time:

1. **CapEx:** current list price per card, times cards needed (from the memory-sizing calculation in `gpu-cluster-sizing.md`).
2. **Networking savings:** if the platform has on-die RDMA fabric (Gaudi 3), the client avoids external scale-up NIC cost — quantify this against the specific BOM, not a generic percentage.
3. **Licensing:** NVIDIA AI Enterprise carries an explicit per-GPU/year fee; AMD ROCm and Intel SynapseAI do not have a direct equivalent — confirm current terms, licensing models change.
4. **Ecosystem/velocity cost:** the software maturity gap (Section B) is a real cost even when unstated — factor engineering time for kernel rewrites or missing tooling into the total cost of adoption, not just hardware.
5. Always caveat: "Pricing subject to current market conditions and vendor lead times. Final pricing confirmed at order stage." — same rule as the NVIDIA TCO model.
6. **Same evidence tier for every vendor.** GPU counts and throughput in a comparison come from the same method for all columns: memory arithmetic, or measured benchmarks. NVIDIA AISim simulations have no AMD or Intel equivalent here; if they appear, add an "Evidence tier" column (arithmetic / simulated / measured) so the comparison does not favour the vendor with a simulator.
