# VAST Data: Storage Reference for GPU Clusters

Last verified: 2026-10-11. Re-verify anything marked Medium or Low before it goes into a client document.
VAST renames and adds products often. Check vastdata.com for current naming before quoting.

## When to read this

- A client or partner names VAST in a GPU cluster, SuperPOD, or NCP design.
- You need to position VAST against DDN, WEKA, Pure, NetApp, Dell, or IBM.
- You need to answer "what is VAST" at architect depth, or handle an objection.

For platform selection across vendors, start with the Storage Platform Selection table in
`gpu-cluster-sizing.md`. This file is the VAST detail behind that row.

## Company snapshot

| Fact | Value | Confidence | Source |
|---|---|---|---|
| Founded | 2016, New York, remote-first | High | Reuters/CNA, Apr 2026 |
| Leadership | Renen Hallak (CEO, co-founder), Jeff Denworth (co-founder), Shachar Fienblit (co-founder, R&D) | High | HPCwire, Bloomberg |
| Valuation | $30B at Series F, closed Apr 2026. Up from $9.1B at Series E, late 2023 | High | VAST press release |
| Series F | About $1B primary plus secondary. Led by Drive Capital, co-led by Access Industries. Fidelity, NEA, Nvidia participated | High | VAST press release |
| Financial state | Profitable, free cash flow positive, about $1B in the bank (company statements) | Medium | HPCwire, Mar 2026 |
| IPO | Stated as possible, no date | High | HPCwire, Bloomberg |
| Named customers | xAI, CoreWeave | Medium | Outlook Business citing Reuters |
| Positioning | "AI Operating System" since 2025. Before: Universal Storage (2019), AI Data Platform (2023) | High | VAST white paper |

## Core architecture: DASE

DASE means Disaggregated Shared Everything. It separates the storage media from the CPUs managing it.

| Component | Role | Confidence |
|---|---|---|
| CNode | Stateless server running protocol and data services. Holds no state, so a CNode failure needs no data migration or rebuild | High |
| DNode / DBox | NVMe enclosure holding storage class memory (SCM) and QLC flash, attached to the NVMe fabric | High |
| ENode | CNode and DNode functions in one physical server. Smaller footprint option | Medium (VAST employee's personal notes) |
| NVMe fabric | Every CNode reaches every SSD in every enclosure directly. Nothing is owned by a single node | High |
| Element Store | Metadata and data layout engine. Holds files, objects, tables, functions, triggers as "elements" | High |

Design consequences to state in a proposal:

- Scale capacity (DNodes) and performance (CNodes) independently.
- No shared-nothing rebalancing when nodes join or fail.
- All metadata lives on persistent SCM, not in CNode memory.

### Flash economics

- **SCM write buffer.** Writes land on SCM first. VAST then lays data onto QLC in full erase blocks grouped
  by expected data lifetime. This cuts garbage collection and write amplification. High.
- **QLC endurance.** VAST backs QLC drives with a 10 year endurance warranty. High (vendor claim).
- **Similarity reduction.** Global, byte-granular data reduction across the whole namespace. VAST quotes a
  fleet average near 3:1. Medium. Vendor figure and heavily workload dependent. Encrypted, compressed, or
  already-tokenised training data reduces far less. Run VAST Probe on the client's data before sizing on it.
- **Locally decodable erasure codes.** Always +4 parity. Stripes up to 146+4. A drive rebuild reads about a
  quarter of the data a conventional erasure code needs. High for the mechanism (VAST glossary), Medium for
  the 146+4 maximum (VAST employee's personal notes).

### Protocols

| Protocol | Detail | Confidence |
|---|---|---|
| NFS | v3 and v4.1. nconnect (up to 16 TCP connections per port), multipath, and NFS over RDMA all supported on v3 and v4.1 | High (VAST KB) |
| GPUDirect Storage | Supported. Needs an RDMA-capable network and an RDMA-enabled mount. Works with or without multipath | High (VAST KB) |
| SMB | Supported | High |
| S3 | Supported | High |
| Block | NVMe/TCP only. No iSCSI, no Fibre Channel. Up to 16 paths per subsystem on discovery. Tested clients: RHEL 8.8, RHEL 9.4, Ubuntu 24.04, ESXi 7.0 U3 and 8.0 | High (VAST KB) |

VAST is not a parallel filesystem with a proprietary client. It gets parallelism from NFS multipath, nconnect,
and RDMA against many CNode virtual IPs. Say this plainly. Clients with a Lustre or GPFS background will ask.

## Software stack: VAST AI OS

| Layer | What it does | Status | Confidence |
|---|---|---|---|
| DataStore | The file, object, and block store. Formerly Universal Storage | Shipping | High |
| DataBase | Tables, vectors, and metadata catalog in one transactional store | Shipping | High |
| DataSpace | Global namespace across clusters and clouds | Shipping | High |
| DataEngine | Event triggers, serverless functions, containers. Includes an event broker | Shipping | High |
| InsightEngine | Ingest, chunk, embed, and index into DataBase vectors for RAG. Built with Nvidia NIMs | Shipping | High |
| SyncEngine | Discovers and migrates data from external S3, file systems, and SaaS into VAST. No extra charge | Shipping (announced Aug 2025) | High |
| AgentEngine | Agent runtime and tool layer inside DataEngine | Announced May 2025. Confirm GA status | Medium |
| PolicyEngine | Inline policy enforcement for agent actions, tamper-proof logs | Announced Feb 2026. Release slated for end of 2026 | High |
| TuningEngine | Captures agent pipeline outcomes and feeds LoRA, supervised fine-tuning, and RL loops | Announced Feb 2026. Release slated for end of 2026 | High |
| Polaris | Global control plane. Available for VAST cloud deployments, multi-cluster orchestration planned | Partial | Medium |

Rule for proposals: only DataStore, DataBase, DataSpace, DataEngine, InsightEngine, and SyncEngine count as
deliverable today. Treat PolicyEngine and TuningEngine as roadmap until VAST confirms GA in writing.

## Nvidia alignment

- Certified datastore for DGX SuperPOD since May 2023. VAST describes itself as the first enterprise NAS certified. High.
- Also listed for BasePOD, GPUDirect, BlueField-3, and Nvidia Cloud Partner storage designs. Medium (reseller ecosystem page).
- CNode-X (Feb 2026): GPU-accelerated, Nvidia-certified CNode servers running the VAST AI OS on GPU hosts.
  OEM delivery through Supermicro and Cisco. No availability date found. Medium.
- Feb 2026 integrations: cuVS for vector search, Sirius for GPU-accelerated SQL on DataBase, NIM microservices,
  BlueField-4 and Spectrum-X for inference context storage. Medium. Performance figures quoted are vendor claims.

Check Nvidia's current SuperPOD and NCP storage partner lists before stating certification in a bid. The
2023 certification is confirmed. Today's list is not.

## Routes to market

- VAST sells software. Hardware comes through partners.
- HPE GreenLake for File Storage runs on VAST software. High.
- Cisco and Supermicro are named hardware and OEM partners. High.
- UK channel terms, distribution, and SCC's own partner status with VAST: NOT VERIFIED. Confirm internally.

## Competitive positioning

| Versus | VAST's argument | Their counter |
|---|---|---|
| DDN (EXAScaler, Infinia) | Standard NFS, no client to install, one tier of flash, enterprise features | Lustre client parallelism, longer HPC track record, benchmark leadership claims |
| WEKA | No client software, QLC cost per TB, data reduction | Client-side parallel filesystem, lower latency claims, cloud-native deployments |
| Pure FlashBlade | Scale and exabyte ceiling, database and pipeline layers | Operational simplicity, Evergreen model, enterprise install base |
| NetApp, Dell PowerScale | Built for flash and GPU scale from the start | Incumbency, existing support contracts, familiar tooling |
| IBM Storage Scale | No client, simpler operations | Mature parallel filesystem, tiering to tape and object |

These rows summarise each vendor's usual sales argument. They are positioning, not benchmark results. Do not
present them to a client as measured fact.

## Objections to expect

1. **Entry size.** VAST targets large deployments. Small inference clusters with tens of TB rarely justify it.
   A single-node NVMe design or an existing enterprise NAS often fits better. Size the workload first.
2. **Cost at small scale.** The economics depend on data reduction and scale. Without both, cost per usable
   TB rises.
3. **NFS, not a parallel client.** Answer with multipath, nconnect, RDMA, and the SuperPOD certification.
4. **Data reduction ratios.** Never size on the 3:1 fleet average. Use measured ratios from VAST Probe.
5. **Upper stack maturity.** The storage core dates from 2019. The database, engine, and agent layers are
   newer. Separate "storage we are buying" from "platform roadmap" in the proposal.
6. **Platform lock-in.** Using DataBase, DataEngine, and InsightEngine ties the RAG and pipeline layers to
   VAST. Storage alone over NFS and S3 stays portable.
7. **Block is NVMe/TCP only.** A blocker for estates standardised on Fibre Channel or iSCSI.

## Sovereign and air-gapped notes

- Software-defined on partner hardware, so on-prem and disconnected deployment is architecturally possible.
- Not verified: UK security accreditations, cleared support staff, air-gapped licensing and upgrade process,
  call-home (VAST Insight) behaviour when disconnected. Ask VAST for written answers before proposing into
  OFFICIAL SENSITIVE or above.

## Where it fits in the four-header proposal format

- **Compute Platform:** CNode-X only, if GPU-hosted VAST services are in scope.
- **Network Fabric:** storage fabric ports, RDMA requirement for GDS, CNode virtual IP pools.
- **Services: Deployment & Integration:** VAST Probe assessment, data migration (SyncEngine), mount and
  multipath configuration on GPU nodes.
- **Support & Governance:** support route (VAST direct or via HPE, Cisco), endurance warranty, roadmap items
  excluded from scope.

## Sizing

No verified VAST sizing rules are held here. CNode to DNode ratios, per-CNode throughput, and minimum
configurations must come from VAST's sizing tool or partner documentation. Do not estimate them.
Use the throughput targets in `gpu-cluster-sizing.md` to set the requirement, then ask VAST to size to it.

## Sources

- VAST glossary: https://vastdata.com/glossary
- VAST DASE overview: https://vastdata.com/how-it-works
- VAST AI OS white paper: https://www.vastdata.com/whitepaper
- VAST KB, NFS performance features: https://kb.vastdata.com/documentation/docs/nfs-features-for-enhanced-performance
- VAST KB, block storage: https://kb.vastdata.com/docs/block-storage-on-vast
- VAST blog, what VAST does (May 2026): https://www.vastdata.com/blog/beyond-the-valuation-what-does-vast-data-actually-do
- VAST press release, SuperPOD certification (May 2023): https://vastdata.com/press-releases/vast-data-achieves-nvidia-dgx-superpod-certification
- StorageReview, VAST Forward 2026: https://www.storagereview.com/news/vast-data-unveils-agentic-ai-os-and-advances-its-thinking-machine-vision
- HPCwire, Series F (Mar 2026): https://www.hpcwire.com/?p=189419
- Bloomberg Law, Series F (Apr 2026): https://news.bloomberglaw.com/private-equity/nvidia-backed-vast-data-triples-value-to-30-billion-mulls-ipo
- Blocks and Files, SyncEngine (Aug 2025): https://www.blocksandfiles.com/ai-ml/2025/08/21/vast-targets-data-sprawl-with-new-syncengine-utility/1598432
- Futuriom, AI OS launch (May 2025): https://www.futuriom.com/articles/news/vast-data-declares-itself-an-ai-operating-system/2025/05
- Glenn Lockwood, personal notes on VAST: https://www.glennklockwood.com/garden/VAST
- WWT, VAST ecosystem: https://wwt.com/partner/vast-data/ecosystem
