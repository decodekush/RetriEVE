# Acme API Gateway Rate Limits (v2.0)

## Request Quotas

In release v2.0, the API gateway raised the sustained quota to `600` requests per minute per tenant key, with a burst ceiling of `100` requests implemented via a Redis Lua token bucket.
Requests authenticate using the `X-API-Key` HTTP header.

## Breaking Changes and Backoff Headers

The custom header `X-Retry-After-Sec` from v1.0 is deprecated and removed in v2.0.
Clients receiving HTTP `429 Too Many Requests` must read the standard RFC-compliant `Retry-After` header.
