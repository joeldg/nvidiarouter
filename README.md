# NVIDIA-SmartRoute-CLI

[![CI](https://github.com/joeldg/nvidiarouter/actions/workflows/ci.yml/badge.svg)](https://github.com/joeldg/nvidiarouter/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.11%20%7C%203.12-blue)](https://github.com/joeldg/nvidiarouter)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

An OpenAI-compatible API gateway for [build.nvidia.com](https://build.nvidia.com)
(NVIDIA NIM) models, with intelligent request routing, a dynamic agent autoscale
engine, multi-key rotation for throughput, and a rich terminal dashboard.

## Features

- **OpenAI-compatible gateway** on `0.0.0.0:9000` — `/v1/chat/completions`,
  `/v1/embeddings`, `/v1/models` (streaming supported).
- **Intelligent routing** — a weighted, word-boundary classifier detects the
  task (code, maths, vision, reasoning, translation, summarization, …) and picks
  the best-suited NIM model, with latency-aware scoring and a confidence signal.
- **Adaptive routing** (optional) — an epsilon-greedy bandit that learns the
  best model per task from real outcomes and shifts traffic over time.
- **Cost intelligence** — per-request cost tracking, a daily budget guardrail,
  and optional cost-aware routing.
- **Vision** — remote image URLs are auto-fetched and inlined as base64 (NVIDIA's
  vision NIM requires inline images).
- **Agent autoscale engine** — complex multi-step code requests are fanned out to
  writer / tester / reviewer sub-agents (each a real NIM call) and composed.
- **Multi-key rotation** — pool several API keys to scale past the ~40 req/min
  per-key free-tier cap, with per-key budgeting and 429 failover.
- **Response caching** — identical non-streaming requests are served from an
  in-memory TTL+LRU cache, skipping the upstream call (big latency/budget win).
- **Model fallback chains** — if a model fails (404/5xx/timeout), the request
  fails over to the next-best model for the task.
- **Circuit breaker** — a repeatedly-failing model is taken out of rotation,
  then probed back in after a cooldown.
- **Backpressure** — a concurrency gate bounds simultaneous upstream requests
  and queues bursts, shedding load (503) when the queue is full.
- **Persistent metrics** — counters optionally survive restarts.
- **Tool / function calling** — `tools`/`tool_choice` pass through and
  `tool_calls` responses are returned unchanged.
- **Resilience** — inbound rate limiting, upstream retry/backoff, configurable
  timeouts, optional inbound API-key auth.
- **Dashboards** — a rich terminal TUI (with a requests/sec sparkline) *and* a
  browser dashboard at `/dashboard` with a live chart, model table, routing log,
  and a **prompt playground** that explains *why* each request routed where it did.
- **Observable** — structured logging (structlog), `/metrics`, health/readiness.

## Installation

```bash
pip install -e ".[dev]"      # from a clone
cp .env.example .env         # then add your NVIDIA API key(s)
```

Get a free API key at <https://build.nvidia.com>. Free models are rate-limited to
~40 requests/minute per key.

## CLI

```bash
nvidia-smartroute start          # start the gateway on 0.0.0.0:9000
nvidia-smartroute dashboard      # launch the TUI (auto-starts the gateway if down)
nvidia-smartroute status         # check whether the gateway is running
nvidia-smartroute config         # print the effective configuration (secrets redacted)
nvidia-smartroute doctor         # diagnose config, connectivity, model availability
nvidia-smartroute discover       # find which NIM models your account can serve
nvidia-smartroute benchmark      # rank registered models by speed/success/throughput
nvidia-smartroute stop           # stop the running gateway (via its PID file)
nvidia-smartroute version
```

`dashboard` starts the gateway automatically if it isn't running and stops it on
exit; pass `--no-start-gateway` to disable that.

Prefer a browser? With the gateway running, open **`http://localhost:9000/dashboard`**
for a live web view (charts, model table, routing log) plus a **playground** that
shows the routing decision — task scores, confidence, selected model, cache/
fallback, latency, tokens, and cost — for any prompt you type.

### Discover and evaluate models

The router only routes to models it knows about. Out of the box it ships a small
built-in set; discover the full set your account can serve and let the router use
them:

```bash
nvidia-smartroute discover              # probe the catalog, save servable models
# (restart the gateway to pick them up)
nvidia-smartroute benchmark             # leaderboard: params, latency, tok/s per model
```

`discover` fetches the NIM catalog, probes each model for servability (a real
1-token request), enriches it with a capability profile (parameter count, tasks,
vision/function-calling), and writes `discovered_models.json`. The router loads
that on top of the built-in defaults. Use `--limit N` to sample, or `--no-probe`
to enrich the whole catalog without servability checks.

`benchmark` is standalone (no gateway needed): it reads the registry, calls the
top-N largest models directly, and ranks them by success, p50 latency, and
generation tok/s — throttled to respect your rate limit. Use `--top N` and
`--per-model K`. Add **`--save`** to write the measured latency/throughput back
into the model profiles so the router prefers benchmarked-fast models (models
also get a size-based latency prior at discovery time, refined by live traffic).
Example output:

```
Model leaderboard (fastest first)
  nvidia/nemotron-3.5-lightning-30b-a3b    30B   325ms  126.9 tok/s
  nvidia/nemotron-3.5-super-vl-120b-a12b  120B   409ms  110.0 tok/s
  nvidia/nemotron-3-ultra-550b-a55b       550B   911ms   53.2 tok/s
  minimaxai/minimax-m3.1-flash            428B  1487ms   32.2 tok/s
  moonshotai/kimi-k3.1-pro               2800B 34122ms    1.4 tok/s
Fastest reliable model: nvidia/nemotron-3.5-lightning-30b-a3b (30B, 126.9 tok/s)
```

### Watch it under load

Run the dashboard in one terminal and drive traffic in another to watch routing,
model selection, cache hits, backpressure, and cost update live:

```bash
# terminal 1 — dashboard (also starts the gateway)
nvidia-smartroute dashboard

# terminal 2 — load generator
nvidia-smartroute stress -n 200 -c 20            # 200 requests, 20 concurrent
nvidia-smartroute stress -n 500 -c 50 --rps 30   # throttled to 30 req/s
```

`stress` uses a varied prompt mix (maths, code, chat, translation, …) so
different tasks and models light up, repeats some prompts to exercise the cache,
and prints a latency/throughput/routing summary at the end.

## API

When using the OpenAI Python client, include `/v1` in `base_url`. The client
appends `chat/completions` itself:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:9000/v1",
    api_key="unused",  # or your gateway key when REQUIRE_API_KEY=True
)
response = client.chat.completions.create(
    model="parkour",
    messages=[{"role": "user", "content": "Design and test a cache"}],
)
```

PARKOUR also accepts `stream=True`. While the multi-agent run executes, the
gateway emits OpenAI-compatible SSE chunks with bounded `parkour_event` metadata
such as planning, worker model calls, node completion, and synthesis. The final
synthesized answer is emitted as ordinary streamed assistant content; progress
metadata is not a dump of prompts, outputs, keys, or the full graph.

If the gateway logs `POST /chat/completions ... 404`, the configured base URL
is missing `/v1`; change it from `http://localhost:9000` to
`http://localhost:9000/v1`.

```bash
# Chat (routed automatically to the best model for the task)
curl http://localhost:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 * 3?"}]}'

# Streaming
curl -N http://localhost:9000/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Hi"}],"stream":true}'

# Vision (a remote image URL is auto-inlined as base64)
curl http://localhost:9000/v1/chat/completions -d '{"messages":[{"role":"user",
  "content":[{"type":"text","text":"What is this?"},
  {"type":"image_url","image_url":{"url":"https://example.com/cat.jpg"}}]}]}'

# Embeddings
curl http://localhost:9000/v1/embeddings -d '{"input":["hello world"]}'
```

Response headers expose routing decisions: `X-Selected-Model`, `X-Task-Type`,
`X-Routing-Confidence`, and (for autoscaled requests) `X-Autoscaled` /
`X-Agent-Count`.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Routed chat (streaming + autoscale) |
| `POST /v1/embeddings` | Embeddings (defaults to `nemotron-3.5-embed-1b`) |
| `GET /v1/models` | Router registry (`?source=upstream` for NVIDIA's catalog) |
| `GET /metrics` | Live metrics, routing stats, per-key budgets (JSON) |
| `GET /metrics/prometheus` | Prometheus text exposition for scraping |
| `GET /dashboard` | Web dashboard + prompt playground |
| `GET /health`, `GET /ready` | Liveness / readiness |

## Configuration

All settings are environment variables (see [.env.example](./.env.example)):

| Variable | Default | Description |
|---|---|---|
| `NVIDIA_API_KEY` | – | Your NIM API key |
| `NVIDIA_API_KEYS` | – | Comma-separated key pool for rotation |
| `PORT` | `9000` | Gateway port |
| `REQUEST_TIMEOUT` | `120` | Upstream read timeout (s); NIM cold-starts are slow |
| `RATE_LIMIT_PER_KEY` | `40` | Per-key outbound budget (NIM free-tier cap) |
| `ENABLE_RATE_LIMIT` / `RATE_LIMIT_REQUESTS` | `True` / `100` | Inbound per-client limit on `/v1/*` |
| `UPSTREAM_MAX_RETRIES` | `3` | Retries on 429/5xx with backoff |
| `ENABLE_CACHE` / `MODEL_CACHE_TTL` | `True` / `300` | Response cache + TTL (s) |
| `ALWAYS_STREAM` | `False` | Stream when `stream` is omitted; explicit `stream=false` returns JSON |
| `ENABLE_MODEL_FALLBACK` / `MAX_MODEL_FALLBACKS` | `True` / `2` | Fail over to next-best model |
| `CIRCUIT_BREAKER_ENABLED` / `CIRCUIT_FAILURE_THRESHOLD` | `True` / `3` | Take failing models out of rotation |
| `MAX_INFLIGHT_REQUESTS` / `MAX_QUEUED_REQUESTS` | `32` / `64` | Concurrency gate + queue depth |
| `PERSIST_METRICS` / `METRICS_FILE` | `False` / … | Persist metrics across restarts |
| `ROUTING_STRATEGY` / `BANDIT_EPSILON` | `static` / `0.1` | `adaptive` = learning bandit |
| `DAILY_BUDGET_USD` / `COST_WEIGHT` | `0` / `0` | Daily spend cap / cost-aware routing |
| `REQUIRE_API_KEY` / `GATEWAY_API_KEYS` | `False` / – | Optional inbound client auth |
| `AUTOSCALE_SEQUENTIAL` | `True` | Run sub-agents one at a time (free-tier safe) |
| `ENABLE_PARKOUR` | `False` | Expose the explicit `parkour` virtual multi-agent model |
| `PARKOUR_CONDUCTOR_MODEL` / `PARKOUR_SYNTHESIZER_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b` | Models used to plan and synthesize PARKOUR runs |
| `PARKOUR_MAX_NODES` / `PARKOUR_MAX_DEPTH` / `PARKOUR_MAX_CONCURRENCY` | `8` / `3` / `4` | PARKOUR graph and worker bounds |
| `PARKOUR_MAX_CALLS` / `PARKOUR_TIMEOUT_SECONDS` | `12` / `300` | PARKOUR call and wall-clock bounds |
| `PARKOUR_MAX_CONTEXT_CHARS` / `PARKOUR_MAX_OUTPUT_CHARS` | `24000` / `24000` | PARKOUR per-node context/output bounds |
| `PARKOUR_MAX_REQUEST_CONTEXT_CHARS` | `400000` | Inbound conversation retained (newest messages first) for synthesis/refinement grounding |
| `PARKOUR_MAX_TOKENS` / `PARKOUR_MAX_COST_USD` | `1000000` / `1.0` | PARKOUR aggregate token and estimated-cost bounds |
| `ENABLE_PARKOUR_RESEARCH` | `False` | Allow PARKOUR workers to use the built-in web-research lane |
| `PARKOUR_RESEARCH_ENDPOINT` / `PARKOUR_RESEARCH_API_KEY` | – / – | HTTPS search-provider endpoint and key (key masked wherever surfaced) |
| `PARKOUR_RESEARCH_MAX_SEARCHES_PER_RUN` / `..._PER_NODE` | `6` / `2` | Research search-count bounds |
| `PARKOUR_RESEARCH_MAX_QUERY_CHARS` / `..._MAX_RESULTS` / `..._SNIPPET_CHARS` | `256` / `5` / `500` | Per-query, per-result, and snippet bounds |
| `PARKOUR_RESEARCH_MAX_BYTES` / `..._TIMEOUT_SECONDS` | `200000` / `15` | Research bytes-retained and wall-clock bounds |
| `PARKOUR_RESEARCH_COST_PER_SEARCH_USD` / `..._MAX_COST_USD` | `0.005` / `0.1` | Estimated per-search and per-run research spend (rolled into PARKOUR cost) |
| `PARKOUR_RESEARCH_ALLOW_DOMAINS` / `..._BLOCK_DOMAINS` | – / – | Comma-separated research domain allow/block lists (block wins) |
| `ENABLE_PARKOUR_REFINEMENT` | `False` | Verify the PARKOUR answer and iteratively refine it under bounds |
| `PARKOUR_VERIFIER_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b` | Model that scores/verifies candidate answers |
| `PARKOUR_REFINE_MAX_ITERATIONS` / `..._MAX_VERIFIER_CALLS` / `..._MAX_REVISION_CALLS` | `2` / `3` / `2` | Refinement loop call bounds |
| `PARKOUR_REFINE_TIMEOUT_SECONDS` / `..._MAX_ADDED_TOKENS` / `..._MAX_ADDED_COST_USD` | `120` / `32000` / `0.5` | Added wall-clock, token, and cost bounds (rolled into PARKOUR budget) |
| `PARKOUR_REFINE_ACCEPT_THRESHOLD` / `..._MIN_IMPROVEMENT` / `..._FEEDBACK_CHARS` | `0.8` / `0.02` / `2000` | Accept score, no-improvement margin, injected-feedback bound |
| `ENABLE_PARKOUR_ENSEMBLE` | `False` | Fan a node's prompt across a distinct-model panel and combine |
| `PARKOUR_ENSEMBLE_MODELS` / `PARKOUR_ENSEMBLE_MAX_SIZE` | – / `3` | Panel member model IDs (≥2 distinct) and max members per node |
| `DEFAULT_EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b` | Embeddings model |
| `LOG_LEVEL` / `LOG_JSON` | `INFO` / `False` | Logging level / JSON output |

### Scaling throughput

NIM free models cap at ~40 requests/minute per key. Add a pool to multiply that:

```bash
NVIDIA_API_KEYS=nvapi-key1,nvapi-key2,nvapi-key3   # ~120 req/min across 3 keys
```

The gateway picks the key with the most remaining budget and fails over to
another key on a 429.

## Docker

```bash
docker build -t nvidia-smartroute .
docker run -p 9000:9000 -e NVIDIA_API_KEY=nvapi-... nvidia-smartroute
```

### Full observability stack (Prometheus + Grafana)

```bash
NVIDIA_API_KEY=nvapi-... docker compose up --build
```

- Gateway → <http://localhost:9000> (web dashboard at `/dashboard`)
- Prometheus → <http://localhost:9090> (scrapes `/metrics/prometheus`)
- Grafana → <http://localhost:3000> (anonymous access; a "NVIDIA SmartRoute"
  dashboard is auto-provisioned)

The gateway exposes Prometheus-format metrics at `GET /metrics/prometheus`
(`nsr_total_requests`, per-model latency/requests/errors/cost, cache, budget,
backpressure) alongside the richer JSON `GET /metrics` used by the dashboards.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

### PARKOUR preview

PARKOUR is disabled by default. Set `ENABLE_PARKOUR=True`, restart the gateway,
and explicitly request `model="parkour"`. A PARKOUR run may make a conductor
call, several bounded worker calls, and a synthesis call, so it costs more and
usually takes longer than a normal completion. Tune `PARKOUR_MAX_NODES`,
`PARKOUR_MAX_CONCURRENCY`, `PARKOUR_MAX_CALLS`, `PARKOUR_TIMEOUT_SECONDS`,
`PARKOUR_MAX_TOKENS`, and `PARKOUR_MAX_COST_USD` together. PARKOUR supports
streaming progress events, but it does not provide true upstream token streaming
for internal worker calls. It still rejects tool execution. Keep the feature
disabled for clients that do not explicitly opt into that tradeoff.

Set `ALWAYS_STREAM=True` to make the gateway return SSE when a client omits the
`stream` field. An explicit `"stream": false` request still returns JSON.

### PARKOUR governed research lane

A separate, server-owned web-research capability lets PARKOUR workers ground
answers in current sources. It is disabled by default and independent of
`ENABLE_PARKOUR`. Set `ENABLE_PARKOUR_RESEARCH=True` and configure
`PARKOUR_RESEARCH_ENDPOINT` (plus `PARKOUR_RESEARCH_API_KEY` if the provider
needs one) to enable it. Arbitrary client-supplied `tools` are still rejected;
only the built-in, bounded `parkour_web_search` capability is available, and
only to server-selected research nodes.

`ENABLE_PARKOUR_RESEARCH=True` by itself does not provide internet access. The
gateway requires a server-side HTTPS search-provider endpoint. If it is missing,
`parkour_trace` reports `research.available=false` with
`reason=provider_endpoint_missing`, and streaming runs emit a bounded
`research_unavailable` event.

All research egress passes through one adapter that blocks private, loopback,
link-local, and other non-public targets (SSRF protection, including after DNS
resolution), enforces the `PARKOUR_RESEARCH_ALLOW_DOMAINS` /
`PARKOUR_RESEARCH_BLOCK_DOMAINS` lists, and never exposes the provider key or
`Authorization` header to workers, logs, or streaming events. Every run is
bounded by the `PARKOUR_RESEARCH_*` search-count, query-length, result-count,
snippet, bytes, wall-clock, and cost limits above; research spend rolls into the
PARKOUR aggregate cost and budget. Identical queries are deduplicated within a
run, and research telemetry is exposed in both JSON `/metrics` and
`/metrics/prometheus` (`nsr_parkour_research_*`).

**Privacy and freshness:** enabling research sends generated search queries to
the configured provider, and answer quality depends on that provider's coverage
and recency. Workers using search return bounded citations; synthesis preserves
cited claims where possible and marks uncited claims as model-derived.

### PARKOUR verify-and-refine loop

An opt-in loop (disabled by default, independent of `ENABLE_PARKOUR`) scores the
synthesized answer with a server-owned verifier and, when it falls short and
budget remains, revises it with the verifier's feedback and re-scores — a
bounded Thinker/Worker/Verifier-style pass inspired by verify-and-refine
coordinators. Set `ENABLE_PARKOUR_REFINEMENT=True` to enable it.

The loop is **guaranteed to terminate**: it stops on the first of verifier
acceptance (score ≥ `PARKOUR_REFINE_ACCEPT_THRESHOLD`), the iteration limit, any
resource limit, or a no-improvement stop when a revision fails to raise the
score by `PARKOUR_REFINE_MIN_IMPROVEMENT`. It returns the **best-scored**
candidate observed (a worse revision never replaces a better earlier answer), a
malformed verdict is treated as a verifier failure rather than an implicit
accept, and any verifier/revision failure is non-fatal — PARKOUR returns the
best answer so far marked *unverified* instead of erroring. Added verifier and
revision tokens/cost roll into the PARKOUR aggregate and daily budget; the loop
adds latency and cost proportional to the iteration and call limits. Refinement
telemetry is exposed in JSON `/metrics` and `/metrics/prometheus`
(`nsr_parkour_refine_*`).

### PARKOUR multi-model ensemble panel

An opt-in panel (disabled by default, independent of `ENABLE_PARKOUR`) gives a
node genuine model diversity: it fans one prompt across an explicit, server-
configured set of **≥2 distinct models in parallel** — bypassing the usual
single-model-per-task routing — and combines their answers. Set
`ENABLE_PARKOUR_ENSEMBLE=True` and list members in `PARKOUR_ENSEMBLE_MODELS`
(deduplicated, `parkour` excluded, capped at `PARKOUR_ENSEMBLE_MAX_SIZE`).

Membership is server-configured only — clients cannot specify it. Each member
routes through the existing key pool, retries, fallback, and circuit breaker,
and cannot select `parkour`. The panel tolerates partial failure (it proceeds on
surviving members and fails only if all fail), combines survivors with the
synthesizer, and rolls all member and combination tokens/cost into the PARKOUR
aggregate. Cost and latency scale roughly with panel size. Ensemble telemetry is
exposed in JSON `/metrics` and `/metrics/prometheus` (`nsr_parkour_ensemble_*`).
If fewer than two distinct members are configured, the node falls back to
ordinary single-model routing.

## Governance

Governed by SpecRegistry. The application is covered by six project-scoped specs
in [`specs/`](./specs) — `GATEWAY_API`, `ROUTING`, `MODEL_DISCOVERY`,
`SECURITY_AND_KEYS`, `OBSERVABILITY`, `COST` — plus the global SDD spec set. Code
entities carry `@spec[FILE#section]` annotations tracing to the governing
sections. Latest `specreg comply`: **PASS (97% coverage, 3% drift)**. See
[SPECREGISTRY.md](./SPECREGISTRY.md) and [AGENTS.md](./AGENTS.md); outstanding
work is in [TODO.md](./TODO.md).
