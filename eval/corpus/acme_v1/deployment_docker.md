# Acme Container & Deployment Guide (v1.0)

## Runtime Image and Workers

The v1.0 container builds on `python:3.11-slim` running as non-root `appuser`.
Application traffic is served by `2` Gunicorn UvicornWorker processes listening on port `8000`.
TLS termination enforces `TLSv1.2` as the minimum protocol version.

## Health and Observability

Liveness checks probe `GET /health` and metrics export on `GET /api/v1/metrics`.
