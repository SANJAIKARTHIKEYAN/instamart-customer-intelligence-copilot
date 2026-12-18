"""Restricted, stateless Flask fixture demo for Render and loopback rehearsal."""
import argparse
import logging
import os
import re
from pathlib import Path
from time import monotonic

from flask import g, request

from . import create_app, history
from .production import AUDIT, RollingLimits, group_for

RENDER_HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.onrender\.com")


def build_app(*, port=8051, render_host=None):
    if not 1024 <= port <= 65535:
        raise ValueError("Invalid service port")
    if render_host is not None and not RENDER_HOST.fullmatch(render_host):
        raise ValueError("Expected the exact Render hostname")
    host = render_host or "127.0.0.1"
    authority = host if render_host else f"{host}:{port}"
    origin = ("https://" if render_host else "http://") + authority
    # The public factory has no refund endpoint and receives no ledger path.
    app = create_app(read_only_demo=True, simulation_db=None)
    app.config.update(TRUSTED_HOSTS=[host], SNAPSHOT_DIR=history.ROOT / "data",
                      DEBUG=False, TESTING=False, PROPAGATE_EXCEPTIONS=False)
    limits = RollingLimits()

    def check_snapshot():
        for name in history.PINS:
            history.verified(name)
        if not app.extensions.get("policy_ready"):
            raise ValueError("Offline policy is unavailable")

    with app.app_context():
        check_snapshot()

    @app.before_request
    def restrict():
        g.t0 = monotonic()
        g.group = group_for(request.method, request.path)
        if not limits.admit(g.group):
            return {"error": "busy"}, 429, {"Retry-After": "60"}
        public_navigation = (
            request.method == "GET"
            and request.path in {"/", "/analytics"}
            and request.headers.get("Sec-Fetch-Mode") == "navigate"
            and request.headers.get("Sec-Fetch-Dest") == "document"
        )
        if (request.host != authority or g.group == "denied"
                or (request.headers.get("Sec-Fetch-Site") == "cross-site"
                    and not public_navigation)
                or request.headers.get("Origin", origin) != origin):
            return {"error": "forbidden"}, 403
        if request.query_string and request.path != "/api/v1/customers":
            return {"error": "invalid_query"}, 400
        if request.method == "POST" and request.headers.get("Origin") != origin:
            return {"error": "forbidden"}, 403
        if request.path == "/api/v1/ready":
            try:
                check_snapshot()
            except Exception:
                return {"error": "demo_unavailable"}, 503

    @app.after_request
    def finish(response):
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if render_host:
            response.headers["Strict-Transport-Security"] = "max-age=86400"
        if hasattr(g, "t0"):
            AUDIT.info("group=%s status=%d ms=%.2f", g.group, response.status_code,
                       (monotonic() - g.t0) * 1000)
        return response

    return app


def main():
    from waitress import create_server

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--local-check", action="store_true")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.local_check:
        port, host, public_name = args.port or 8051, "127.0.0.1", None
    else:
        if os.environ.get("RENDER") != "true" or args.port is not None:
            parser.error("Use --local-check off Render")
        host = "0.0.0.0"
        public_name = os.environ.get("RENDER_EXTERNAL_HOSTNAME", "")
        try:
            port = int(os.environ["PORT"])
        except (KeyError, ValueError):
            parser.error("Missing or invalid Render port")
    logging.basicConfig(level=logging.CRITICAL, format="%(message)s", force=True)
    waitress_logger = logging.getLogger("waitress")
    waitress_logger.handlers[:] = [logging.NullHandler()]
    waitress_logger.propagate = False
    AUDIT.setLevel(logging.INFO)
    try:
        app = build_app(port=port, render_host=public_name)
        server = create_server(app, host=host, port=port,
                               threads=4, connection_limit=32, backlog=32,
                               channel_timeout=20, cleanup_interval=5,
                               max_request_body_size=8192, max_request_header_size=8192,
                               clear_untrusted_proxy_headers=True,
                               log_untrusted_proxy_headers=False,
                               expose_tracebacks=False, log_socket_errors=False,
                               ident="demo")
        print("Read-only synthetic demo ready to serve", os.getpid(), flush=True)
        try:
            server.run()
        finally:
            server.close()
    except Exception:
        parser.exit(1, "Demo unavailable. Check the host, port and pinned artifacts.\n")


if __name__ == "__main__":
    main()
