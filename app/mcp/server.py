"""MCP server for the AML tools (plan.md section 25, phase 1.1).

  python -m app.mcp.server                                   # stdio: Claude Desktop and local development
  python -m app.mcp.server --http --host 0.0.0.0 --port 8100  # streamable HTTP; needs MCP_API_KEY

HTTP callers send "Authorization: Bearer <MCP_API_KEY>". Every tool is read-only: none changes a case, decision or
alert. The case pipeline does not use this server; it calls the services directly, so it pays no extra process or
token cost. The tools are in app/mcp/tools.py.
"""

import argparse
import hmac
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import get_settings
from app.mcp import tools
from app.schemas.query import QuerySpec

server: MCPServer[Any] = MCPServer(
    name="aml-tools",
    instructions=(
        "Read-only tools for an AML case. Parties are case tokens such as PARTY_001, never names. "
        "Graph queries are named templates (fan_out, fan_in, cycle) over a window of at most 7 days. "
        "For who sent or received money, use counterparties. "
        "Cite transaction IDs from tool results only."
    ),
)


def _run(fn: Callable[..., Any], *args: Any) -> Any:
    """A refusal becomes a ToolError, so the caller sees the reason instead of a crash."""
    try:
        return fn(*args)
    except tools.Refused as exc:
        raise ToolError(str(exc)) from exc


@server.tool()
def graph_template(name: str, account_id: str, start: str, end: str, case_id: int | None = None) -> list[dict[str, Any]]:
    """Runs a named graph template (fan_out, fan_in or cycle) for one account between two ISO 8601 timestamps, at
    most 7 days apart. Returns the matching paths with their transaction IDs."""
    return _run(tools.graph_template, name, account_id, start, end, case_id)


@server.tool()
def counterparties(account_id: str, start: str, end: str, case_id: int | None = None) -> dict[str, Any]:
    """Who sent money to an account ("in") and who received money from it ("out") between two ISO 8601 timestamps,
    at most 7 days apart. Counts and per-currency totals cover the whole window; the largest 20 transactions per side
    are listed with their IDs. Self-transfers are counted apart."""
    return _run(tools.counterparties, account_id, start, end, case_id)


@server.tool()
def screen_party(case_id: int, party_token: str) -> dict[str, Any]:
    """Screens one party of a case against the sanctions and PEP lists. party_token is a case token such as PARTY_001.
    Returns dataset, entity id, score and programme for each hit; never a name."""
    return _run(tools.screen_party, case_id, party_token)


@server.tool()
def score_account(account_id: str) -> dict[str, Any]:
    """Stored model scores for an account: the latest triage scores and a summary of model alerts."""
    return _run(tools.score_account, account_id)


@server.tool()
def query_cases(spec: QuerySpec) -> list[dict[str, Any]]:
    """Lists cases matching a validated filter: status, risk range, alert rule, creation dates and a limit (1 to 100)."""
    return _run(tools.query_cases, spec)


@server.tool()
def case_events(case_id: int, limit: int = 200) -> list[dict[str, Any]]:
    """The audit trail of a case, oldest first (at most 500 events)."""
    return _run(tools.case_events, case_id, limit)


class BearerKey:
    """ASGI middleware: HTTP requests need "Authorization: Bearer <key>". Other scopes (lifespan) pass through."""

    def __init__(self, app: ASGIApp, key: str) -> None:
        self.app = app
        self.expected = f"Bearer {key}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            given = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(given, self.expected):
                await PlainTextResponse("unauthorized", status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def http_app(key: str, host: str) -> ASGIApp:
    if not key:
        raise SystemExit("MCP_API_KEY is not set; the HTTP transport refuses to start without it")
    # Stateless JSON responses: each tool call is one request, which suits nginx and a single worker.
    return BearerKey(server.streamable_http_app(stateless_http=True, json_response=True, host=host), key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--http", action="store_true", help="streamable HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    if not args.http:
        server.run("stdio")
        return
    import uvicorn

    uvicorn.run(http_app(get_settings().mcp_api_key, args.host), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
