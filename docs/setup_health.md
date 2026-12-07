# 📊 Monitoring, Grafana, Prometheus & Health Checks Guide

Integrating **Prometheus**, **Grafana**, and **Health Checking Probes** into this RAG system provides real-time observability across the entire pipeline (API throughput, vector search latency, Ollama inference time, and service availability).

---

## 🏛️ Observability Architecture

```mermaid
flowchart LR
    subgraph AppServer["⚡ FastAPI RAG Backend (:8000)"]
        direction TB
        App[main.py]
        MetricsEndpoint["/metrics (Prometheus Exporter)"]
        LiveEndpoint["/health/live (Liveness)"]
        ReadyEndpoint["/health/ready (Readiness: Pinecone + Ollama)"]
    end

    subgraph Monitoring["📊 Observability Stack"]
        Prometheus["🔥 Prometheus (:9090)\nScrapes /metrics"]
        Grafana["📈 Grafana (:3000)\nVisual Dashboards & Alerts"]
        UptimeKuma["🟢 Uptime Kuma / Health Pings\nPings /health/ready"]
    end

    Prometheus -->|Scrapes every 10s| MetricsEndpoint
    Grafana -->|Queries PromQL| Prometheus
    UptimeKuma -->|HTTP 200 Checks| ReadyEndpoint
    UptimeKuma -->|Alerts on 503| Slack[Slack / Email / Discord]
```

---

## 1. Add Prometheus Metrics to FastAPI

### Step 1: Install Dependencies

```bash
pip install prometheus-fastapi-instrumentator prometheus-client
```

### Step 2: Implement `/metrics` & Custom RAG Metrics in `main.py`

Add custom domain counters and histograms to measure vector retrieval, cache ratios, and LLM inference:

```python
# --- Monitoring & Metrics Imports ---
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

# 1. Define RAG Domain Metrics
RAG_CACHE_HITS = Counter("rag_pdf_cache_hits_total", "Number of PDFs resolved from cache")
RAG_CACHE_MISSES = Counter("rag_pdf_cache_misses_total", "Number of new PDFs embedded")
RAG_EMBEDDING_TIME = Histogram(
    "rag_embedding_seconds",
    "Time spent generating embeddings",
    buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0]
)
RAG_PINECONE_QUERY_TIME = Histogram(
    "rag_pinecone_query_seconds",
    "Time spent querying Pinecone vector database",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
)
RAG_LLM_GENERATION_TIME = Histogram(
    "rag_llm_generation_seconds",
    "Time spent waiting for Ollama LLM answer synthesis",
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
)

# 2. Expose Prometheus Instrumentator
Instrumentator().instrument(app).expose(app, endpoint="/metrics")
```

Track them in your endpoints:

```python
# In /api/upload:
if rag_engine.check_embeddings_exist(pdf_hash, index=index):
    RAG_CACHE_HITS.inc()
else:
    RAG_CACHE_MISSES.inc()
    with RAG_EMBEDDING_TIME.time():
        # create_and_store_embeddings(...)
        pass

# In /api/chat:
with RAG_PINECONE_QUERY_TIME.time():
    # results = index.query(...)
    pass

with RAG_LLM_GENERATION_TIME.time():
    # ollama.generate(...)
    pass
```

---

## 2. Implement Deep Health Check Endpoints

Add **Liveness** and **Readiness** probes to `main.py`:

```python
import httpx
from fastapi.responses import JSONResponse

@app.get("/health/live", tags=["Health"])
def liveness_check():
    """Liveness probe: verifies the process is running."""
    return {"status": "alive"}

@app.get("/health/ready", tags=["Health"])
async def readiness_check():
    """Readiness probe: verifies all upstream dependencies (Pinecone & Ollama)."""
    checks = {
        "pinecone": False,
        "ollama": False,
        "models_loaded": False,
    }

    # 1. Check Embedder in Memory
    if hasattr(app.state, "embedder") and app.state.embedder is not None:
        checks["models_loaded"] = True

    # 2. Check Pinecone Index
    try:
        if hasattr(app.state, "index"):
            stats = app.state.index.describe_index_stats()
            checks["pinecone"] = True
    except Exception as e:
        logger.warning(f"Pinecone health check failed: {e}")

    # 3. Check Local Ollama Daemon
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            res = await client.get("http://127.0.0.1:11434/api/tags")
            if res.status_code == 200:
                checks["ollama"] = True
    except Exception as e:
        logger.warning(f"Ollama health check failed: {e}")

    # Return 200 if all dependencies are healthy, 503 if degraded
    is_ready = all(checks.values())
    status_code = 200 if is_ready else 503
    return JSONResponse(
        status_code=status_code,
        content={"status": "ready" if is_ready else "degraded", "checks": checks}
    )
```

---

## 3. Prometheus Configuration (`prometheus.yml`)

Create a `prometheus.yml` configuration file in your monitoring directory:

```yaml
global:
  scrape_interval: 10s
  evaluation_interval: 10s

scrape_configs:
  - job_name: "rag_fastapi"
    metrics_path: "/metrics"
    static_configs:
      - targets: ["host.docker.internal:8000"] # or 'localhost:8000' if running on host
```

---

## 4. One-Click `docker-compose.yml` for Prometheus & Grafana

Create a `docker-compose.yml` to spin up both Prometheus and Grafana simultaneously:

```yaml
version: "3.8"

services:
  prometheus:
    image: prom/prometheus:latest
    container_name: rag_prometheus
    restart: unless-stopped
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
    ports:
      - "9090:9090"
    extra_hosts:
      - "host.docker.internal:host-gateway"

  grafana:
    image: grafana/grafana:latest
    container_name: rag_grafana
    restart: unless-stopped
    ports:
      - "3000:3000"
    depends_on:
      - prometheus
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
```

Run:
```bash
docker compose up -d
```

---

## 5. Grafana Dashboard Queries (PromQL)

Once Grafana is running at `http://localhost:3000` (Default credentials: `admin` / `admin`), add Prometheus as a Data Source (`http://prometheus:9090`), then build these panels:

| Metric Panel | PromQL Query | Description |
| :--- | :--- | :--- |
| **API Request Rate (QPS)** | `rate(http_requests_total[1m])` | Requests per second across all endpoints |
| **P95 Total Response Time** | `histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m]))` | 95th percentile HTTP latency |
| **P95 Ollama LLM Latency** | `histogram_quantile(0.95, rate(rag_llm_generation_seconds_bucket[5m]))` | Time taken by Llama 3.2 to generate answers |
| **P95 Pinecone Query Time** | `histogram_quantile(0.95, rate(rag_pinecone_query_seconds_bucket[5m]))` | Vector search speed |
| **PDF Cache Hit Ratio** | `rate(rag_pdf_cache_hits_total[5m]) / (rate(rag_pdf_cache_hits_total[5m]) + rate(rag_pdf_cache_misses_total[5m]))` | Percentage of uploads saved from re-embedding |
| **Fatal Errors by Code** | `sum by (error_code) (rate(http_requests_total{status=~"402|403|500|503"}[5m]))` | Quota/Auth/Offline failures |

---

## 6. Other Health Checking & Observability Tools

1. **[Uptime Kuma](https://github.com/louislam/uptime-kuma)** *(Self-hosted, easy setup)*:
   - Configure an HTTP monitor targeting `http://localhost:8000/health/ready`.
   - Alert notifications: Sends Discord, Slack, or Telegram alerts if Ollama dies or Pinecone credentials fail.
2. **[OpenTelemetry](https://opentelemetry.io/) + [Jaeger](https://www.jaegertracing.io/)**:
   - For distributed tracing. Generates span traces showing exact millisecond breakdown: `PDF Parse (120ms)` → `Batch Embed (340ms)` → `Pinecone Upsert (85ms)` → `Ollama Generation (1.8s)`.
3. **[Langfuse](https://langfuse.com/) / [Arize Phoenix](https://phoenix.arize.com/)**:
   - Specialized LLM tracing tools that capture retrieved context chunks, token counts, and hallucination scores.
