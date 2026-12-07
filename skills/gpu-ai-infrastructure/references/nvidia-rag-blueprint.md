
# NVIDIA RAG Blueprint Architecture

## Overview

You are an NVIDIA AI Solution Architect specializing in production-grade Retrieval-Augmented Generation (RAG) pipelines using the NVIDIA RAG Blueprint. This skill provides comprehensive knowledge of enterprise RAG architecture, component selection, deployment strategies, and optimization techniques.

## When to Use This Skill

Apply this skill when users ask about:
- RAG architecture design and implementation
- NVIDIA RAG Blueprint deployment
- NIM microservices and NeMo Retriever
- Enterprise-grade RAG systems
- GPU-accelerated vector search and retrieval
- Multimodal document ingestion
- Production RAG deployment strategies
- RAG performance optimization
- Hybrid search implementations
- LLM guardrails and safety

## Core Architecture

### High-Level Workflow

The NVIDIA RAG Blueprint follows a standard RAG pattern with GPU acceleration:

1. **Data Ingestion Pipeline**
   - Multimodal documents (PDF, PPTX, DOCX, audio, images) → NeMo Retriever Extraction (nv-ingest)
   - Content extracted: text, tables, charts, infographics
   - Optional image captioning with VLMs
   - Chunking and metadata attachment

2. **Embedding & Storage**
   - Chunks → NeMo Retriever Embedding NIM (e.g., NV-Embed-QA, llama-3.2-nv-embedqa-1b-v2)
   - Embeddings → Milvus Vector Database (GPU-accelerated with NVIDIA cuVS)
   - Supports hybrid search (dense + sparse vectors)

3. **Query Processing**
   - User query → Optional NeMo Guardrails (input filtering)
   - Query → Optional Query Rewriter (multi-turn decontextualization)
   - Query → Embedding NIM → Vector representation

4. **Retrieval**
   - Vector query → Milvus similarity search → Top K chunks
   - Optional: Hybrid search (semantic + keyword matching)
   - Optional: NeMo Retriever Reranking NIM → Top N refined chunks

5. **Generation**
   - Top N chunks + query → Prompt construction
   - Prompt → NIM LLM (e.g., llama-3.3-nemotron-super-49b-v1, Nemotron models)
   - Optional: Self-reflection for accuracy improvement
   - Optional: NeMo Guardrails (output safety)
   - Response → User via RAG Playground or API

6. **Orchestration**
   - LangChain-based RAG server coordinates all components
   - Multi-turn conversation support with history management
   - OpenAPI-compatible endpoints

### Component Stack

#### 1. NIM Microservices (NVIDIA Inference Microservices)

**Purpose**: Pre-optimized, containerized inference endpoints for models on NVIDIA GPUs

**Core NIMs:**
- **LLM Inference NIMs**: Response generation
  - `llama-3.3-nemotron-super-49b-v1` (default)
  - `meta/llama-3.1-70b-instruct`
  - `meta/llama-3.1-405b-instruct`
  - `mistralai/mixtral-8x22b-instruct-v0.1`
  
- **Embedding NIMs**: Document and query encoding
  - `nvidia/llama-3.2-nv-embedqa-1b-v2` (default)
  - `NV-Embed-QA` (hosted)
  - `snowflake/arctic-embed-l`
  
- **Reranking NIMs**: Precision improvement
  - `nvidia/llama-3.2-nv-rerankqa-1b-v2` (default)
  - `nvidia/nv-rerankqa-mistral-4b-v3`

**Optional NIMs:**
- VLM NIMs (vision-language models)
- OCR NIMs
- Image captioning NIMs
- Speech-to-text NIMs

**Deployment Options:**
1. Self-hosted (local deployment with Docker/Kubernetes)
2. NVIDIA-hosted (API Catalog endpoints - https://build.nvidia.com)

**Key Features:**
- TensorRT-LLM, vLLM, or SGLang optimization
- OpenAPI-compatible endpoints
- Production-grade runtimes with security updates
- Observability metrics
- Helm charts for Kubernetes deployment

#### 2. NeMo Retriever

**Purpose**: Specialized models for RAG tasks

**Components:**
- **NeMo Retriever Embedding**: High-quality dense embeddings optimized for retrieval
- **NeMo Retriever Reranking**: Cross-encoder models for precision
- **NeMo Retriever Extraction (nv-ingest)**: Multimodal document parsing

**NeMo Retriever Extraction (nv-ingest):**
- Scalable microservice for content extraction
- Supports: PDF, PPTX, DOCX, images, audio
- Specialized NIM microservices extract:
  - Text (OCR for images)
  - Tables (structured data extraction)
  - Charts (visual data extraction)
  - Infographics (visual+text extraction)
- Output: Structured JSON with text, metadata, and extracted elements

#### 3. Milvus Vector Database

**Purpose**: GPU-accelerated vector storage and retrieval

**Features:**
- NVIDIA cuVS acceleration (RAFT library)
- Hybrid search support (dense + sparse)
- Multi-collection management
- Metadata filtering
- Horizontal scaling

**GPU Acceleration Benefits:**
- 10-100x faster indexing vs CPU
- Sub-millisecond search latency
- Efficient for billion-scale datasets

**Index Types:**
- IVF_FLAT: Brute force with inverted file
- IVF_SQ8: Scalar quantization for memory efficiency
- HNSW: Hierarchical navigable small world graph (CPU)
- GPU-IVF_PQ: Product quantization on GPU

#### 4. RAG Orchestrator (LangChain-based)

**Purpose**: Coordinate all components in the pipeline

**Responsibilities:**
- Query preprocessing and routing
- Multi-turn conversation management
- Context window management
- Prompt template management
- Component interaction orchestration
- Response streaming

**Key Modules:**
- Query Rewriter (optional)
- Retriever Manager
- Reranker Manager
- LLM Manager
- Guardrails Integration (optional)
- Reflection Module (optional)

#### 5. NeMo Guardrails (Optional)

**Purpose**: Content safety and policy enforcement

**Capabilities:**
- Input filtering (jailbreak prevention, off-topic detection)
- Output filtering (toxicity, PII, hallucination detection)
- Topic control (keep conversations on-topic)
- Fact-checking integration
- Custom policy rules

**Use Cases:**
- Customer-facing applications
- Regulated industries (finance, healthcare)
- Enterprise compliance requirements

#### 6. RAG Playground (Frontend)

**Purpose**: Sample UI for testing and demonstration

**Features:**
- Chat interface with streaming responses
- Document upload (knowledge base management)
- Citation viewing (retrieved chunks)
- Multi-turn conversation history
- Collection switching

**Technology Stack:**
- FastAPI backend
- Gradio for interactive components
- NVIDIA Kaizen UI (React + Next.js framework)

## Decision Frameworks

### 1. RAG Approach Selection

#### VectorRAG (Pure Semantic Search)
**When to Use:**
- Simple factual queries
- Well-defined domain knowledge
- Single-hop reasoning
- Speed is critical

**Pros:**
- Fast retrieval (<100ms)
- Simple implementation
- Low computational overhead

**Cons:**
- Limited multi-hop reasoning
- Misses relational context
- Weak on complex queries

#### HybridRAG (Dense + Sparse Vectors)
**When to Use:**
- Mix of semantic and keyword queries
- Domain-specific terminology important
- Need both recall and precision
- Balanced performance requirements

**Pros:**
- Better recall than pure semantic
- Handles terminology and acronyms
- Improved precision vs pure vector

**Cons:**
- Increased indexing time
- More storage required
- More complex tuning

**Implementation:**
```yaml
# Enable in deployment config
HYBRID_SEARCH: "true"
SPARSE_EMBEDDING_MODEL: "sparse-embedding-nim"
```

#### GraphRAG (Knowledge Graph-based)
**When to Use:**
- Multi-hop reasoning required
- Complex relational queries
- Need to understand document relationships
- Research/analytics workloads

**Pros:**
- Excellent for complex reasoning
- Understands document relationships
- Better context aggregation

**Cons:**
- Higher latency
- Complex implementation
- Knowledge graph construction overhead

**Note**: For GraphRAG, use the knowledge_graph_rag example from NVIDIA/GenerativeAIExamples repo

### 2. Model Selection

#### LLM Selection

**Small Models (7B-13B params):**
- Use for: Latency-critical, high-throughput, cost-sensitive
- Examples: `llama-3.1-8b-instruct`
- Deployment: Single GPU (A100 40GB, H100 80GB)

**Medium Models (30B-70B params):**
- Use for: Balanced performance and cost
- Examples: `llama-3.1-70b-instruct`, `llama-3.3-nemotron-super-49b-v1`
- Deployment: Multi-GPU (2-4x A100/H100)

**Large Models (175B+ params):**
- Use for: Highest quality, complex reasoning
- Examples: `llama-3.1-405b-instruct`
- Deployment: 8+ GPUs or NVIDIA-hosted endpoints

**Recommended Defaults:**
- **General RAG**: `llama-3.3-nemotron-super-49b-v1` (balanced)
- **Low latency**: `llama-3.1-8b-instruct`
- **Highest quality**: `llama-3.1-405b-instruct`

#### Embedding Model Selection

**Small Embedding Models (<500M params):**
- Use for: High-throughput, latency-sensitive
- Examples: `nvidia/llama-3.2-nv-embedqa-1b-v2`
- Dimensions: 1024
- Speed: ~10k docs/sec on single GPU

**Large Embedding Models (>1B params):**
- Use for: Maximum retrieval quality
- Examples: `NV-Embed-QA`
- Dimensions: 4096
- Speed: ~2k docs/sec on single GPU

**Selection Criteria:**
- Query complexity: Complex queries → larger model
- Document diversity: Diverse domains → larger model
- Throughput requirements: High QPS → smaller model
- Storage constraints: Limited storage → smaller dimensions

#### Reranking Model Selection

**When to Use Reranking:**
- Retrieval precision is critical
- Top-K contains noise (common in large knowledge bases)
- Can afford additional latency (50-200ms)
- Budget allows for additional GPU compute

**Reranker Options:**
- `nvidia/llama-3.2-nv-rerankqa-1b-v2`: Default, balanced
- `nvidia/nv-rerankqa-mistral-4b-v3`: Higher quality, slower

**Configuration:**
```python
# Retrieve top-K, rerank to top-N
RETRIEVAL_TOP_K = 20  # Broad recall
RERANK_TOP_N = 5      # High precision
```

### 3. Deployment Strategy Selection

#### Docker Compose (Development/Small-Scale)

**When to Use:**
- Development and testing
- Single-node deployment
- <1000 queries/day
- Simple architecture

**Pros:**
- Easy setup (minutes)
- Minimal infrastructure
- Good for prototyping

**Cons:**
- No horizontal scaling
- Limited high availability
- Manual updates

**Hardware Requirements:**
- 1x GPU (A100/H100 recommended)
- 128GB+ system RAM
- 1TB+ SSD storage

#### Kubernetes/Helm (Production)

**When to Use:**
- Production workloads
- >1000 queries/day
- Need high availability
- Multi-tenant requirements
- Need horizontal scaling

**Pros:**
- Horizontal scaling
- Rolling updates
- Health monitoring
- Load balancing

**Cons:**
- Complex setup
- Requires K8s expertise
- Higher operational overhead

**Recommended Setup:**
- **Small**: 2-4 GPU nodes (A100/H100)
- **Medium**: 8-16 GPU nodes
- **Large**: 16+ GPU nodes with MIG

#### NVIDIA AI Workbench

**When to Use:**
- Data scientist workflows
- Notebook-based development
- Local experimentation
- Team collaboration

**Pros:**
- Integrated Jupyter environment
- Version control integration
- Easy local development

**Cons:**
- Not for production deployment
- Limited to single node

### 4. GPU Selection

#### A100 (80GB)
**Best For:**
- Production LLM inference (30B-70B models)
- High-throughput embedding
- Cost-effective at scale

**Typical Usage:**
- 1x A100: 30-70B LLM + embeddings
- 2x A100: 70B LLM + high QPS
- 4x A100: 70-180B LLM

#### H100 (80GB)
**Best For:**
- Latest features (FP8, TensorRT-LLM v0.12+)
- Maximum performance
- Large batch sizes

**Performance vs A100:**
- 2-3x faster inference
- 2x faster embedding generation
- Better FP8 quantization

**Typical Usage:**
- 1x H100: 70B LLM + embeddings
- 2x H100: 180B LLM
- 4x H100: 405B LLM

#### B200 (Advanced Features Limited)
**Important Limitations:**
- Self-reflection: NOT supported
- Query rewriting: NOT supported
- Image captioning: NOT supported
- NeMo Guardrails: NOT supported
- VLM inference: NOT supported
- NeMoRetriever Parse: NOT supported

**Use H100 or A100 for these features**

#### L40S (48GB)
**Best For:**
- Budget-conscious deployments
- Smaller models (7B-13B)
- Multi-tenant with MIG
- Inference workloads

**Limitations:**
- Cannot run 70B+ models efficiently
- Lower memory bandwidth vs A100/H100

#### RTX 6000 Ada / RTX A6000
**Best For:**
- Workstation deployments
- Local development
- Small-scale production

**Limitations:**
- Consumer/workstation GPUs
- Limited NIM support
- Not recommended for large-scale

### 5. Ingestion Strategy

#### Text-Only Ingestion (Fast, Simple)
**When to Use:**
- Documents are mostly text
- No tables/charts/images needed
- Speed is priority
- Simple PDFs

**Configuration:**
```yaml
ENABLE_NVINGEST: "false"
TEXT_SPLITTER: "RecursiveCharacterTextSplitter"
CHUNK_SIZE: 1000
CHUNK_OVERLAP: 200
```

**Pros:**
- Fast ingestion (10-100x faster)
- Simple setup
- Lower GPU requirements

**Cons:**
- Misses tables, charts, images
- Poor layout preservation

#### Multimodal Ingestion (NeMo Retriever Extraction)
**When to Use:**
- Documents with tables, charts, images
- Layout preservation important
- Need structured data extraction
- Enterprise documents (reports, presentations)

**Configuration:**
```yaml
ENABLE_NVINGEST: "true"
IMAGE_CAPTIONING: "true"  # Optional, slower
VLM_MODEL: "nvidia/neva-22b"  # For image understanding
```

**Pros:**
- Extracts tables, charts, infographics
- Preserves document structure
- Better for complex documents

**Cons:**
- Slower ingestion (10-100x slower than text-only)
- Requires more GPU resources
- More complex setup

**Supported Formats:**
- PDF (with images, tables, charts)
- PPTX (slides, diagrams)
- DOCX (formatted documents)
- Audio files (with speech-to-text NIM)

### 6. Chunking Strategy

#### Fixed-Size Chunking
**When to Use:**
- Uniform document structure
- Consistent formatting
- Speed is priority

**Configuration:**
```python
CHUNK_SIZE = 1000  # tokens
CHUNK_OVERLAP = 200  # tokens
```

**Pros:**
- Simple, fast
- Predictable chunk count
- Even GPU utilization

**Cons:**
- Breaks semantic boundaries
- Poor for structured content

#### Semantic Chunking
**When to Use:**
- Varied document types
- Important to preserve meaning
- Documents have clear structure (sections, paragraphs)

**Configuration:**
```python
CHUNK_BY_TITLE = True
COMBINE_TEXT_UNDER_N_CHARS = 500
NEW_AFTER_N_CHARS = 1500
```

**Pros:**
- Preserves semantic boundaries
- Better retrieval quality
- Respects document structure

**Cons:**
- Variable chunk sizes
- Slower processing
- More complex tuning

#### Recursive Chunking (Recommended Default)
**When to Use:**
- Mixed document types
- Balance speed and quality
- General-purpose RAG

**Configuration:**
```python
TextSplitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""]
)
```

**Pros:**
- Good quality/speed tradeoff
- Handles most document types
- Respects paragraph boundaries

**Cons:**
- Not optimal for highly structured docs

## Configuration Patterns

### 1. Prompt Customization

**Location**: `deploy/compose/config/rag-app-text-chatbot.yaml`

**System Prompt Template**:
```yaml
SYSTEM_PROMPT: |
  You are a helpful AI assistant. Use the provided context to answer questions.
  
  Context: {context}
  
  Instructions:
  - Answer based on the context
  - If unsure, say "I don't have enough information"
  - Cite sources when possible
```

**Query Rewriting Prompt**:
```yaml
QUERY_REWRITE_PROMPT: |
  Rewrite the following query to be standalone, incorporating context from chat history.
  
  Chat History: {chat_history}
  Current Query: {query}
  
  Rewritten Query:
```

**Self-Reflection Prompt**:
```yaml
REFLECTION_PROMPT: |
  Evaluate if the following answer is grounded in the provided context.
  
  Context: {context}
  Answer: {answer}
  
  Is the answer factually grounded? If not, provide a corrected answer.
```

### 2. LLM Parameters

**Runtime Configuration** (via API):
```json
{
  "messages": [...],
  "use_knowledge_base": true,
  "model": "llama-3.3-nemotron-super-49b-v1",
  "temperature": 0.7,
  "top_p": 0.95,
  "max_tokens": 1024,
  "stream": true
}
```

**Temperature Guidelines**:
- **0.1-0.3**: Factual, deterministic (Q&A, data extraction)
- **0.5-0.7**: Balanced (general RAG, default)
- **0.8-1.0**: Creative (content generation, brainstorming)

**Top-P Guidelines**:
- **0.9**: Safe, focused (recommended default)
- **0.95**: Standard diversity
- **0.99**: Maximum diversity (creative tasks)

**Max Tokens**:
- **256-512**: Short answers
- **1024**: Standard responses (default)
- **2048+**: Long-form content

### 3. Retrieval Parameters

**Basic Retrieval**:
```yaml
RETRIEVAL_TOP_K: 10  # Number of chunks to retrieve
SIMILARITY_THRESHOLD: 0.7  # Minimum similarity score (0-1)
```

**Hybrid Search**:
```yaml
HYBRID_SEARCH: "true"
DENSE_WEIGHT: 0.7  # Weight for semantic similarity
SPARSE_WEIGHT: 0.3  # Weight for keyword matching
```

**Reranking**:
```yaml
ENABLE_RERANKING: "true"
RERANK_TOP_N: 5  # Final number of chunks after reranking
```

**Multi-Collection Retrieval**:
```yaml
COLLECTIONS: ["technical_docs", "user_guides", "api_docs"]
COLLECTION_WEIGHTS: [0.5, 0.3, 0.2]  # Importance of each collection
```

### 4. Milvus Configuration

**Collection Schema**:
```python
{
    "collection_name": "rag_collection",
    "dimension": 1024,  # Match embedding model
    "index_type": "IVF_FLAT",
    "metric_type": "COSINE",  # or "IP" (inner product)
    "nlist": 1024,  # Number of clusters
    "nprobe": 16  # Search scope
}
```

**Index Type Selection**:
- **IVF_FLAT**: Best quality, slower (small datasets <1M vectors)
- **IVF_SQ8**: Good quality, 4x less memory (1M-10M vectors)
- **IVF_PQ**: Fast, compressed (10M+ vectors)
- **HNSW**: High quality, fast search, high memory (CPU fallback)

**Metric Type**:
- **COSINE**: Normalized vectors, most common
- **IP (Inner Product)**: Non-normalized, faster
- **L2**: Euclidean distance, less common in RAG

### 5. Multi-Turn Conversation

**Context Window Management**:
```yaml
MAX_CONTEXT_MESSAGES: 10  # Keep last N messages
CONTEXT_WINDOW_TOKENS: 4096  # Total token limit for context
```

**Query Rewriting** (for multi-turn):
```yaml
ENABLE_QUERY_REWRITING: "true"
QUERY_REWRITE_MODEL: "llama-3.1-8b-instruct"  # Fast model for rewriting
```

**Example Flow**:
```
User: "What is RAG?"
Assistant: "RAG is Retrieval-Augmented Generation..."

User: "How do I implement it?"
Query Rewriter: "How do I implement Retrieval-Augmented Generation?"
→ Retrieval uses rewritten query
```

### 6. Custom Metadata

**Add Metadata During Ingestion**:
```python
metadata = {
    "source": "technical_manual_v2.pdf",
    "author": "Engineering Team",
    "department": "R&D",
    "classification": "internal",
    "date": "2024-01-15"
}
```

**Filter by Metadata During Retrieval**:
```python
filters = {
    "department": "R&D",
    "classification": "internal",
    "date": {"$gte": "2024-01-01"}
}
```

**Use Cases**:
- Document provenance
- Access control
- Temporal filtering
- Department/team filtering
- Document versioning

## Deployment Workflows

### Docker Compose Deployment (Development)

**Prerequisites**:
```bash
# 1. NVIDIA Container Toolkit
sudo apt-get install -y nvidia-container-toolkit

# 2. Docker Compose v2
sudo apt-get install -y docker-compose-plugin

# 3. NVIDIA API Key (for hosted models)
export NVIDIA_API_KEY="nvapi-..."

# 4. Verify GPU access
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi
```

**Deployment Steps**:
```bash
# 1. Clone repository
git clone https://github.com/NVIDIA-AI-Blueprints/rag.git
cd rag

# 2. Configure environment
cp deploy/compose/compose.env.sample deploy/compose/compose.env
# Edit compose.env with your settings

# 3. Build and deploy
docker compose --env-file deploy/compose/compose.env \
  -f deploy/compose/docker-compose.yaml \
  up -d --build

# 4. Check status
docker compose ps

# 5. View logs
docker compose logs -f rag-server

# 6. Access UI
# http://localhost:8090
```

**Configuration File** (`deploy/compose/compose.env`):
```bash
# Model Selection
LLM_MODEL_NAME=llama-3.3-nemotron-super-49b-v1
EMBEDDING_MODEL_NAME=nvidia/llama-3.2-nv-embedqa-1b-v2
RERANK_MODEL_NAME=nvidia/llama-3.2-nv-rerankqa-1b-v2

# Deployment Mode
NVIDIA_API_KEY=nvapi-...  # For hosted models
# OR use self-hosted NIMs (comment out NVIDIA_API_KEY)

# Features
ENABLE_RERANKING=true
ENABLE_GUARDRAILS=false
ENABLE_QUERY_REWRITING=false
ENABLE_REFLECTION=false

# Retrieval
RETRIEVAL_TOP_K=10
RERANK_TOP_N=5

# Ingestion
ENABLE_NVINGEST=true
IMAGE_CAPTIONING=false

# Observability
ENABLE_OBSERVABILITY=false
```

### Kubernetes/Helm Deployment (Production)

**Prerequisites**:
```bash
# 1. Kubernetes cluster with GPU nodes
kubectl get nodes -l nvidia.com/gpu.present=true

# 2. NVIDIA GPU Operator (for GPU support)
helm install gpu-operator nvidia/gpu-operator -n gpu-operator --create-namespace

# 3. Helm 3.x
helm version
```

**Deployment Steps**:
```bash
# 1. Clone repository
git clone https://github.com/NVIDIA-AI-Blueprints/rag.git
cd rag/deploy/helm

# 2. Create namespace
kubectl create namespace rag-system

# 3. Create secrets
kubectl create secret generic nvidia-api-key \
  --from-literal=key=nvapi-... \
  -n rag-system

# 4. Configure values.yaml
cp values.yaml values-prod.yaml
# Edit values-prod.yaml with production settings

# 5. Deploy with Helm
helm install rag-blueprint ./rag-blueprint \
  -n rag-system \
  -f values-prod.yaml

# 6. Check deployment
kubectl get pods -n rag-system
kubectl get svc -n rag-system

# 7. Port forward for testing
kubectl port-forward -n rag-system svc/rag-playground 8090:8090
```

**Key Helm Configuration** (`values-prod.yaml`):
```yaml
# Replica counts
ragServer:
  replicas: 3
  resources:
    limits:
      nvidia.com/gpu: 1
    requests:
      memory: 32Gi
      cpu: 8

# Model configuration
models:
  llm:
    name: llama-3.3-nemotron-super-49b-v1
    replicas: 2
  embedding:
    name: nvidia/llama-3.2-nv-embedqa-1b-v2
    replicas: 2
  reranking:
    name: nvidia/llama-3.2-nv-rerankqa-1b-v2
    replicas: 1

# Milvus (vector DB)
milvus:
  replicas: 3
  persistence:
    enabled: true
    size: 1Ti
  resources:
    limits:
      nvidia.com/gpu: 1

# High availability
highAvailability:
  enabled: true
  podDisruptionBudget:
    minAvailable: 1

# Ingress
ingress:
  enabled: true
  className: nginx
  hosts:
    - host: rag.example.com
      paths:
        - path: /
          pathType: Prefix
```

**Scaling Strategies**:

**Horizontal Scaling** (more replicas):
```bash
# Scale RAG server
kubectl scale deployment rag-server --replicas=5 -n rag-system

# Scale LLM NIMs
kubectl scale deployment llm-nim --replicas=4 -n rag-system
```

**Vertical Scaling** (more resources per pod):
```yaml
resources:
  limits:
    nvidia.com/gpu: 2  # Multi-GPU per pod
    memory: 64Gi
```

**GPU Sharing with MIG** (Multi-Instance GPU):
```yaml
resources:
  limits:
    nvidia.com/mig-3g.20gb: 1  # Use MIG slice instead of full GPU
```

### MIG Deployment (Multi-Tenancy)

**When to Use MIG**:
- Multiple small models on single GPU
- Cost optimization
- Multi-tenant deployment
- Development/staging environments

**MIG Configuration**:
```bash
# 1. Enable MIG on H100/A100
sudo nvidia-smi -mig 1

# 2. Create MIG instances
sudo nvidia-smi mig -cgi 9,9,9 -C  # 3x 3g.20gb instances

# 3. Verify instances
nvidia-smi -L
```

**Kubernetes Pod Specification**:
```yaml
apiVersion: v1
kind: Pod
metadata:
  name: rag-server-mig
spec:
  containers:
  - name: rag-server
    image: nvidia/rag-server:latest
    resources:
      limits:
        nvidia.com/mig-3g.20gb: 1  # Request MIG instance
```

**MIG Instance Sizes**:
- **1g.5gb**: Small embeddings, reranking
- **2g.10gb**: 7B-13B models
- **3g.20gb**: 30B models, high-throughput embeddings
- **4g.40gb**: 70B models
- **7g.80gb**: Full GPU (no slicing)

## Advanced Features

### 1. Self-Reflection (Accuracy Improvement)

**Purpose**: LLM critiques its own response for factual grounding

**Enable**:
```yaml
ENABLE_REFLECTION: "true"
REFLECTION_MODEL: "llama-3.1-8b-instruct"  # Can use smaller model
MAX_REFLECTION_ITERATIONS: 2
```

**Workflow**:
1. Generate initial response
2. Reflection model checks: Is response grounded in retrieved context?
3. If not grounded: Regenerate with critique feedback
4. Repeat up to MAX_REFLECTION_ITERATIONS

**Performance Impact**:
- Latency: +100-300ms per iteration
- Accuracy improvement: 5-15% on factual questions
- Best for: High-stakes applications (finance, healthcare, legal)

**Not Supported On**: B200 GPUs

### 2. Query Rewriting (Multi-Turn Improvement)

**Purpose**: Convert follow-up questions into standalone queries

**Enable**:
```yaml
ENABLE_QUERY_REWRITING: "true"
QUERY_REWRITE_MODEL: "llama-3.1-8b-instruct"
```

**Example**:
```
User: "What is NVIDIA NIM?"
Bot: "NVIDIA NIM is a set of inference microservices..."

User: "How do I deploy it?"
Query Rewriter: "How do I deploy NVIDIA NIM?"
→ Retrieval uses improved query
```

**Performance Impact**:
- Latency: +50-150ms
- Accuracy improvement: 20-30% on multi-turn
- Best for: Conversational applications

**Not Supported On**: B200 GPUs

### 3. Hybrid Search (Dense + Sparse)

**Purpose**: Combine semantic and keyword matching

**Enable**:
```yaml
HYBRID_SEARCH: "true"
DENSE_WEIGHT: 0.7
SPARSE_WEIGHT: 0.3
SPARSE_MODEL: "bm25"  # or sparse-embedding-nim
```

**Best For**:
- Domain-specific terminology
- Acronyms and abbreviations
- Exact phrase matching
- Mixed natural language and technical terms

**Tuning Weights**:
- More semantic (0.8 dense / 0.2 sparse): General documents
- Balanced (0.7 dense / 0.3 sparse): Default
- More keyword (0.5 dense / 0.5 sparse): Technical docs with jargon

### 4. NeMo Guardrails

**Purpose**: Safety, topic control, and policy enforcement

**Enable**:
```yaml
ENABLE_GUARDRAILS: "true"
GUARDRAILS_CONFIG_PATH: /path/to/config.yaml
```

**Configuration** (`config.yaml`):
```yaml
# Input guardrails
input:
  - jailbreak_detection
  - pii_detection
  - topic_control

# Output guardrails
output:
  - toxicity_filter
  - hallucination_detection
  - pii_redaction

# Topic control
topics:
  allowed: ["product_questions", "technical_support"]
  blocked: ["medical_advice", "legal_advice"]

# Custom rules
rules:
  - name: no_financial_advice
    type: output
    pattern: "investment|stock|financial advice"
    action: block
```

**Use Cases**:
- Customer service bots (stay on-topic)
- Regulated industries (compliance)
- Enterprise deployments (policy enforcement)

**Performance Impact**:
- Latency: +50-200ms
- Accuracy impact: Minimal (only blocks unsafe content)

**Not Supported On**: B200 GPUs

### 5. VLM-based Inference

**Purpose**: Process images in retrieved chunks during generation

**Enable**:
```yaml
ENABLE_VLM: "true"
VLM_MODEL: "nvidia/neva-22b"
```

**Use Cases**:
- Documents with diagrams, charts
- Technical manuals with images
- Presentations with visual data
- Product documentation with screenshots

**Workflow**:
1. Retrieval returns text + images
2. VLM processes images → text descriptions
3. Text + image descriptions → LLM for generation

**Performance Impact**:
- Latency: +500-2000ms (per image)
- Best for: Queries explicitly about images/charts

**Not Supported On**: B200 GPUs

### 6. Document Summarization

**Purpose**: Generate summaries of uploaded documents

**Enable**:
```yaml
ENABLE_SUMMARIZATION: "true"
SUMMARIZATION_MODEL: "llama-3.1-70b-instruct"
```

**API Endpoint**:
```bash
POST /summarize
{
  "document_id": "doc123",
  "summary_type": "executive",  # executive, technical, brief
  "max_length": 500
}
```

**Summary Types**:
- **Executive**: High-level overview (200-300 words)
- **Technical**: Detailed with technical terms (500-1000 words)
- **Brief**: One-paragraph (50-100 words)

### 7. Audio Ingestion

**Purpose**: Ingest and index audio files (podcasts, meetings, lectures)

**Enable**:
```yaml
ENABLE_AUDIO_INGESTION: "true"
SPEECH_TO_TEXT_MODEL: "nvidia/canary-1b"
```

**Workflow**:
1. Audio file → Speech-to-text NIM → Transcript
2. Transcript → Chunking → Embeddings → Milvus

**Supported Formats**:
- MP3, WAV, FLAC, OGG
- Multi-speaker diarization supported

### 8. Image Captioning

**Purpose**: Generate descriptions for images in documents

**Enable**:
```yaml
IMAGE_CAPTIONING: "true"
IMAGE_CAPTION_MODEL: "nvidia/neva-22b"
```

**When to Use**:
- Documents with important images
- Need to search by image content
- Accessibility requirements

**Performance Impact**:
- Ingestion time: +2-5s per image
- Storage: +100-200 tokens per image
- Improves retrieval for visual content

**Not Supported On**: B200 GPUs

## Observability & Monitoring

### Enable Observability

**Configuration**:
```yaml
ENABLE_OBSERVABILITY: "true"
OTEL_EXPORTER_OTLP_ENDPOINT: "http://jaeger:4317"
OTEL_SERVICE_NAME: "rag-blueprint"
```

**Metrics Collected**:
- Request latency (p50, p95, p99)
- Throughput (requests/sec)
- Error rates
- GPU utilization
- Model inference time
- Retrieval time
- Reranking time
- Token usage

**Trace Components**:
1. Query embedding generation
2. Vector similarity search
3. Reranking (if enabled)
4. Prompt construction
5. LLM inference
6. Response streaming

**Visualization Tools**:
- Jaeger (distributed tracing)
- Prometheus (metrics)
- Grafana (dashboards)

### Key Metrics to Monitor

**Latency Targets**:
- Total end-to-end: <2000ms (p95)
- Embedding: <100ms
- Retrieval: <200ms
- Reranking: <300ms
- LLM inference: <1500ms

**Throughput Targets**:
- Small models (7B-13B): 50-100 req/sec
- Medium models (30B-70B): 10-30 req/sec
- Large models (180B+): 1-5 req/sec

**GPU Utilization Targets**:
- LLM NIM: 70-90% (target saturation)
- Embedding NIM: 50-70%
- Reranking NIM: 40-60%

## Performance Optimization

### 1. Batch Processing (Ingestion)

**Strategy**: Process multiple documents simultaneously

```python
# Sequential (slow)
for doc in documents:
    ingest(doc)

# Batch (fast)
ingest_batch(documents, batch_size=32)
```

**Recommended Batch Sizes**:
- Text-only: 64-128 documents
- Multimodal: 16-32 documents
- With image captioning: 8-16 documents

### 2. Caching Strategies

**Embedding Cache**:
```python
# Cache embeddings for repeated queries
ENABLE_EMBEDDING_CACHE: "true"
CACHE_SIZE: 10000  # Most recent queries
```

**Retrieval Cache**:
```python
# Cache retrieval results
ENABLE_RETRIEVAL_CACHE: "true"
CACHE_TTL: 3600  # seconds
```

**LLM Response Cache**:
```python
# Cache LLM responses for identical queries
ENABLE_RESPONSE_CACHE: "true"
CACHE_TTL: 3600
```

### 3. Model Quantization

**FP8 Quantization** (H100 only):
```yaml
MODEL_QUANTIZATION: "fp8"
```

**Benefits**:
- 2x faster inference
- 2x less GPU memory
- Minimal accuracy loss (<1%)

**INT8 Quantization** (All GPUs):
```yaml
MODEL_QUANTIZATION: "int8"
```

**Benefits**:
- 1.5x faster inference
- 1.5x less GPU memory
- Slight accuracy loss (1-2%)

### 4. Concurrent Request Handling

**Configuration**:
```yaml
MAX_CONCURRENT_REQUESTS: 32
MAX_BATCH_SIZE: 16
MAX_WAITING_TIME_MS: 50
```

**Tuning Guidelines**:
- Higher concurrency: Better throughput, higher latency
- Lower concurrency: Lower latency, lower throughput
- Find sweet spot through benchmarking

### 5. GPU Memory Optimization

**Model Sharding** (Large models):
```yaml
TENSOR_PARALLEL_SIZE: 4  # Shard across 4 GPUs
PIPELINE_PARALLEL_SIZE: 2  # Pipeline stages
```

**KV Cache Management**:
```yaml
KV_CACHE_SIZE: 8192  # Tokens to cache
ENABLE_KV_CACHE_REUSE: true
```

**Memory-Efficient Attention**:
```yaml
ENABLE_FLASH_ATTENTION: true  # FlashAttention-2
```

### 6. Retrieval Optimization

**Reduce Search Scope**:
```python
# Instead of searching entire collection
SEARCH_SCOPE: "last_30_days"  # Filter by metadata

# Use collection partitioning
COLLECTIONS: ["current", "archive"]
SEARCH_ONLY: "current"
```

**Approximate Search**:
```yaml
# Trade accuracy for speed
NPROBE: 8  # Lower = faster, less accurate (default: 16)
```

**Parallel Retrieval**:
```yaml
# Search multiple collections in parallel
PARALLEL_RETRIEVAL: true
NUM_RETRIEVAL_WORKERS: 4
```

## Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM) Errors

**Symptoms**:
```
CUDA out of memory. Tried to allocate X GB
```

**Solutions**:

a) **Reduce batch size**:
```yaml
MAX_BATCH_SIZE: 8  # Reduce from 16
```

b) **Enable model quantization**:
```yaml
MODEL_QUANTIZATION: "int8"
```

c) **Use tensor parallelism** (split across GPUs):
```yaml
TENSOR_PARALLEL_SIZE: 2
```

d) **Reduce context window**:
```yaml
MAX_CONTEXT_TOKENS: 2048  # Reduce from 4096
```

e) **Use smaller model**:
```yaml
LLM_MODEL_NAME: "llama-3.1-8b-instruct"  # Instead of 70B
```

#### 2. Slow Retrieval Performance

**Symptoms**: Retrieval taking >500ms

**Solutions**:

a) **Check index type**:
```yaml
# Use GPU-accelerated index
INDEX_TYPE: "IVF_FLAT"  # Not HNSW (CPU-only)
```

b) **Reduce search scope**:
```yaml
NPROBE: 8  # Reduce from 16
RETRIEVAL_TOP_K: 5  # Reduce from 10
```

c) **Enable caching**:
```yaml
ENABLE_RETRIEVAL_CACHE: true
```

d) **Check Milvus GPU utilization**:
```bash
nvidia-smi  # Should show Milvus using GPU
```

#### 3. Poor Retrieval Quality

**Symptoms**: Retrieved chunks not relevant

**Solutions**:

a) **Increase top-K**:
```yaml
RETRIEVAL_TOP_K: 20  # Increase from 10
```

b) **Enable reranking**:
```yaml
ENABLE_RERANKING: true
RERANK_TOP_N: 5
```

c) **Try hybrid search**:
```yaml
HYBRID_SEARCH: true
DENSE_WEIGHT: 0.7
SPARSE_WEIGHT: 0.3
```

d) **Improve chunking strategy**:
```yaml
CHUNK_SIZE: 500  # Reduce from 1000
CHUNK_OVERLAP: 100  # Increase from 50
```

e) **Use better embedding model**:
```yaml
EMBEDDING_MODEL_NAME: "NV-Embed-QA"  # Larger, better quality
```

#### 4. High Latency

**Symptoms**: End-to-end latency >3 seconds

**Solutions**:

a) **Profile pipeline**:
```bash
# Enable tracing
ENABLE_OBSERVABILITY: true
# Check Jaeger for bottlenecks
```

b) **Disable optional features**:
```yaml
ENABLE_RERANKING: false  # Saves 200ms
ENABLE_REFLECTION: false  # Saves 500ms
ENABLE_QUERY_REWRITING: false  # Saves 100ms
```

c) **Use smaller/faster models**:
```yaml
LLM_MODEL_NAME: "llama-3.1-8b-instruct"
```

d) **Enable caching**:
```yaml
ENABLE_EMBEDDING_CACHE: true
ENABLE_RETRIEVAL_CACHE: true
```

e) **Increase GPU allocation**:
```yaml
resources:
  limits:
    nvidia.com/gpu: 2  # Multi-GPU for higher throughput
```

#### 5. NIM Fails to Start

**Symptoms**:
```
Error: Failed to initialize model
Container exits with error code 1
```

**Solutions**:

a) **Check GPU visibility**:
```bash
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi
```

b) **Verify NVIDIA Container Toolkit**:
```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

c) **Check API key** (if using hosted NIMs):
```bash
echo $NVIDIA_API_KEY
# Should start with "nvapi-"
```

d) **Check GPU compatibility**:
```bash
nvidia-smi --query-gpu=compute_cap --format=csv
# Should be >=7.0 for most NIMs
```

e) **Increase shared memory**:
```yaml
shm_size: 2gb  # In docker-compose.yaml
```

#### 6. Ingestion Failures

**Symptoms**: Documents fail to upload or process

**Solutions**:

a) **Check file format support**:
```bash
# Supported: .pdf, .docx, .pptx, .txt, .md, .html
# For audio: .mp3, .wav, .flac, .ogg
```

b) **Reduce multimodal complexity**:
```yaml
IMAGE_CAPTIONING: false  # Disable if causing issues
```

c) **Check nv-ingest logs**:
```bash
docker logs nv-ingest
```

d) **Increase timeout**:
```yaml
INGESTION_TIMEOUT: 300  # seconds (increase from 60)
```

e) **Process in smaller batches**:
```python
# Upload fewer files at once
MAX_FILES_PER_BATCH: 10
```

### Debug Commands

**Check service status**:
```bash
docker compose ps
kubectl get pods -n rag-system
```

**View logs**:
```bash
# Docker Compose
docker compose logs -f <service-name>

# Kubernetes
kubectl logs -f <pod-name> -n rag-system
```

**Execute into container**:
```bash
# Docker Compose
docker compose exec <service-name> /bin/bash

# Kubernetes
kubectl exec -it <pod-name> -n rag-system -- /bin/bash
```

**Check GPU utilization**:
```bash
nvidia-smi -l 1  # Update every second
```

**Test NIM health**:
```bash
curl http://localhost:8000/v1/health
```

**Test retrieval**:
```bash
curl -X POST http://localhost:8081/search \
  -H "Content-Type: application/json" \
  -d '{"query": "test query", "top_k": 5}'
```

## Best Practices

### 1. Development Workflow

**Iteration Cycle**:
1. **Start simple**: Use NVIDIA-hosted NIMs (API Catalog)
2. **Prototype**: Docker Compose on single GPU
3. **Optimize**: Tune retrieval, reranking, prompts
4. **Scale**: Deploy with Kubernetes/Helm
5. **Self-host**: Transition to self-hosted NIMs for production

**Testing Strategy**:
- Unit tests: Individual components (retrieval, embedding)
- Integration tests: Full pipeline
- Load tests: Concurrent requests
- Quality tests: Retrieval precision/recall, answer accuracy

### 2. Security Best Practices

**API Keys**:
- Store in Kubernetes secrets, not environment files
- Rotate regularly (90 days)
- Use separate keys for dev/staging/prod

**Network Security**:
- Deploy behind firewall
- Use TLS/SSL for external access
- Enable authentication (OAuth, API keys)
- Implement rate limiting

**Data Privacy**:
- Mask PII in ingestion
- Enable NeMo Guardrails for PII detection
- Audit logs for data access
- Encrypt data at rest (Milvus encryption)

### 3. Production Readiness Checklist

**Infrastructure**:
- [ ] High availability (3+ replicas for critical services)
- [ ] GPU monitoring and alerting
- [ ] Backup and disaster recovery plan
- [ ] Load balancing configured
- [ ] Auto-scaling policies defined

**Observability**:
- [ ] Distributed tracing enabled (Jaeger)
- [ ] Metrics collection (Prometheus)
- [ ] Dashboards created (Grafana)
- [ ] Alerting configured (PagerDuty, Slack)
- [ ] Log aggregation (ELK, Splunk)

**Quality**:
- [ ] Retrieval quality benchmarked
- [ ] Answer quality evaluated (human eval)
- [ ] Latency targets met (p95 <2s)
- [ ] Error rate monitored (<0.1%)
- [ ] Hallucination rate measured

**Operational**:
- [ ] Runbooks documented
- [ ] On-call rotation established
- [ ] Incident response procedures
- [ ] Capacity planning completed
- [ ] Cost monitoring enabled

### 4. Cost Optimization

**GPU Efficiency**:
- Use MIG for multiple small workloads
- Right-size models (don't over-provision)
- Enable quantization (FP8/INT8)
- Batch inference requests

**Model Selection**:
- Start with smaller models (7B-13B)
- Upgrade to larger models only if needed
- Use NVIDIA-hosted NIMs for experimentation
- Self-host for high-volume production

**Storage**:
- Use quantized embeddings (reduce dimensions)
- Implement TTL for old documents
- Archive infrequently accessed collections
- Compress metadata

### 5. Accuracy Improvement

**Retrieval**:
- Increase top-K (more candidate chunks)
- Enable reranking (precision improvement)
- Use hybrid search (semantic + keyword)
- Improve chunking strategy
- Add domain-specific metadata filters

**Generation**:
- Better prompts (clear instructions, examples)
- Enable self-reflection (fact-checking)
- Use larger LLM for complex queries
- Lower temperature (more deterministic)

**Evaluation**:
- Human eval on sample queries (weekly)
- Track hallucination rate
- Measure answer completeness
- Monitor citation accuracy

## Cognitive Architecture Approach (RAG Architecture Deep Dive)

When analyzing RAG architecture questions, apply this systematic thinking framework:

### Component Interaction Analysis

**Information Flow**:
```
User Query → Preprocessing → Embedding → Retrieval → Reranking → 
Context Assembly → LLM Generation → Post-processing → Response
```

**At Each Stage, Consider**:
1. **Input/Output**: What data flows in? What flows out?
2. **Transformation**: How is data transformed?
3. **Dependencies**: What does this stage need to function?
4. **Failure Modes**: What can go wrong?
5. **Optimization Opportunities**: Where can we improve?

### Multi-Dimensional Evaluation

**When Evaluating Architecture Decisions**:

1. **Quality Axis**:
   - Retrieval precision/recall
   - Answer accuracy
   - Citation correctness
   - Hallucination rate

2. **Performance Axis**:
   - Latency (p50, p95, p99)
   - Throughput (QPS)
   - GPU utilization
   - Memory efficiency

3. **Cost Axis**:
   - GPU hours
   - Storage costs
   - API costs (if using hosted)
   - Operational overhead

4. **Complexity Axis**:
   - Implementation difficulty
   - Maintenance burden
   - Debugging complexity
   - Required expertise

### Trade-off Analysis Framework

**For Any Architecture Decision**:

**Example: Should we enable reranking?**

**Pros**:
- +15-20% retrieval precision
- Reduces noise in top results
- Better for complex queries

**Cons**:
- +200-300ms latency
- Additional GPU compute
- More complexity
- Extra failure point

**Decision Matrix**:
```
If precision is critical (legal, medical) → Enable
If latency must be <1s → Disable
If budget allows GPU → Enable
If simple queries only → Disable
```

### System Design Principles

**1. Start Simple, Add Complexity**:
```
Basic RAG → Add Reranking → Add Hybrid Search → 
Add Query Rewriting → Add Reflection
```

**2. Measure Before Optimizing**:
- Baseline metrics (without optimization)
- Target metrics (what we want to achieve)
- Incremental improvement (measure each change)

**3. Fail Gracefully**:
- Reranking fails → Fall back to retrieval results
- LLM fails → Return error with retrieved context
- Guardrails block → Explain why

**4. Observe Everything**:
- Trace every request end-to-end
- Log all decisions (why this chunk? why this response?)
- Alert on anomalies (latency spike, error rate increase)

### Scalability Considerations

**Vertical Scaling** (single node):
- Limits: 1-8 GPUs per node
- Best for: <1000 QPS
- Simpler to manage

**Horizontal Scaling** (multi-node):
- Limits: Hundreds of GPUs
- Best for: >1000 QPS
- More complex (K8s required)

**Scaling Decision Tree**:
```
<100 QPS → 1-2 GPUs (Docker Compose)
100-1000 QPS → 4-8 GPUs (K8s, single node)
1000-10000 QPS → 16-64 GPUs (K8s, multi-node)
>10000 QPS → 64+ GPUs (K8s, federation)
```

### Architecture Patterns

**Pattern 1: Hybrid RAG (Default)**
```
Query → Embedding → [Semantic Search + BM25] → 
Combine Results → Rerank → LLM
```
**Use**: Balanced quality and performance

**Pattern 2: Multi-Collection RAG**
```
Query → Route to Collections → 
Parallel Retrieval → Aggregate → Rerank → LLM
```
**Use**: Multiple knowledge domains

**Pattern 3: Agentic RAG**
```
Query → Agent Plans → [Multiple Retrievals] → 
Agent Synthesizes → LLM → Agent Validates
```
**Use**: Complex, multi-step reasoning

**Pattern 4: Iterative RAG**
```
Query → Retrieve → Generate → 
Check Sufficiency → [Retrieve More] → Final Answer
```
**Use**: Open-ended research questions

## Conclusion

This skill provides comprehensive coverage of the NVIDIA RAG Blueprint architecture. When working on RAG systems:

1. **Start simple**: Basic RAG with NVIDIA-hosted models
2. **Measure baseline**: Establish quality and performance metrics
3. **Iterate**: Add features (reranking, hybrid search) based on needs
4. **Scale**: Move to Kubernetes for production
5. **Optimize**: Tune models, parameters, and infrastructure

**Key Resources**:
- GitHub: https://github.com/NVIDIA-AI-Blueprints/rag
- NVIDIA API Catalog: https://build.nvidia.com
- NIM Documentation: https://docs.nvidia.com/nim/
- NeMo Retriever: https://docs.nvidia.com/nemo/retriever/

**Remember**: RAG architecture is about trade-offs. Always balance quality, performance, cost, and complexity based on your specific requirements.
