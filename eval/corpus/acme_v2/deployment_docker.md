# Acme Container & Deployment Guide (v2.0)

## Runtime Image and Workers

The v2.0 container upgrades to `python:3.12-slim` running as non-root `appuser` with read-only root filesystem support.
Traffic is served by `4` Uvicorn worker processes on port `8000` with `uvloop` enabled.
TLS termination enforces `TLSv1.3` as the minimum protocol version.

## Health and Observability

Kubernetes readiness probes target `GET /readyz`, liveness probes hit `GET /health`, and Prometheus scrapes `/metrics` alongside JSON cost summaries on `GET /api/v1/metrics`.
