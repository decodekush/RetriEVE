# Acme API Gateway Rate Limits (v1.0)

## Request Quotas

In release v1.0, the API gateway enforces a sliding-window limit of `120` requests per minute per tenant key, with a short burst allowance of `20` requests.
Requests authenticate using the `X-API-Key` HTTP header.

## Backoff Headers

When throttled with HTTP `429 Too Many Requests`, v1.0 returns the custom header `X-Retry-After-Sec` indicating wait duration in seconds.
