# ADR-009 — No MCP servers in V1

**Status:** Accepted · 2026-09-06

## Context
Context.md proposed Dataset, Experiment and Analysis MCP servers. MCP standardises tool exposure across clients.

## Options
1. MCP servers now.
2. Direct function calls behind a `ToolGateway` + `PolicyEngine`, MCP later.

## Decision
Option 2.

## Why
MCP's value is **reuse across clients you do not control**. In V1 there is exactly one client: our own LangGraph runtime. Introducing MCP now buys a transport, a serialization boundary and three more processes to run, monitor and debug — in exchange for a benefit that does not yet exist. Context.md §21 reaches the same conclusion; this ADR makes it binding.

The learning MCP would provide — tool schemas, permissioning, risk levels, timeouts, structured errors — comes from the `ToolGateway` and `PolicyEngine` instead, which we need regardless.

## Consequences
- Every tool is defined once with a Pydantic input/output schema, a risk level and a timeout, and is invoked only through the gateway. **This is deliberately MCP-shaped**, so adopting MCP later is an adapter, not a rewrite.
- We give up tool discoverability by external clients. Nobody wants it yet.

## Revisit when
Someone wants to drive these tools from a client we do not own — an IDE assistant, another team's agent. Then wrap the existing gateway in one MCP server; roughly two days, because the gateway already forces the right shape.

**Optional week-13 bonus:** do exactly that for the dataset tools. It demonstrates MCP competence without any of the V1 cost.
