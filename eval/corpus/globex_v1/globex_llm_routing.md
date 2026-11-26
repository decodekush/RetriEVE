# Globex Cost-Aware LLM Routing Policy (v1.0)

## Complexity Threshold and Models

Globex routes queries using a zero-LLM heuristic classifier with complexity threshold `0.38`.
Queries scoring below `0.38` route to `gemini-2.5-flash` (simple tier), while multi-hop comparisons, trade-off analyses, and SQL/stack-trace debugging route to `gemini-2.5-pro` (complex tier).

## Hallucination Guardrails

If hybrid retrieval returns zero chunks above minimum relevance score, the pipeline short-circuits before calling any LLM and returns the fixed insufficient-context response.
