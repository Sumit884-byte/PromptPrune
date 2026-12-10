"""Vercel entry point: the FastAPI app from promptprune.server.

vercel.json rewrites every path to /api/index?_pp_path=<original path>; this wrapper puts the
original path back before FastAPI routes the request.
"""
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from promptprune.server import app as _app  # noqa: E402


async def app(scope, receive, send):
    if scope["type"] == "http":
        pairs = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
        orig = [v for k, v in pairs if k == "_pp_path"]
        if orig:
            path = "/" + orig[0].lstrip("/")
            rest = urlencode([(k, v) for k, v in pairs if k != "_pp_path"]).encode()
            scope = {**scope, "path": path, "raw_path": path.encode(), "query_string": rest}
    await _app(scope, receive, send)
