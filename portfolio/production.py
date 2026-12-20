"""Waitress rehearsal. Only loopback can bind. No online provider configuration."""
import argparse
from collections import deque
import logging
from os import getpid
from pathlib import Path
import re
from threading import Lock
from time import monotonic

from flask import request, g

from . import create_app, history, volume

ASSETS = frozenset({"analytics.css","analytics.js","dashboard.css","dashboard.js",
                    "policy.css","policy.js","support.js","public.css","public.js"})
READ = frozenset({"/", "/analytics", "/api/v1/schema", "/api/v1/summary", "/api/v1/analytics",
                  "/api/v1/segments", "/api/v1/retention", "/api/v1/customers", "/api/v1/evaluation"})
HEALTH = {"/api/v1/live", "/api/v1/ready"}
POST = {"/api/v1/predict":"predict", "/api/v1/policy":"policy", "/api/v1/triage":"triage"}
CAPS = {"health":120, "static":240, "read":120, "predict":60, "policy":6, "triage":12,
        "denied":60}
HOST = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
AUDIT = logging.getLogger("portfolio.access")


class RollingLimits:
    """One bucket per route group, shared across threads in this process only."""
    def __init__(self):
        self.hits = {k:deque() for k in CAPS}
        self.guard = Lock()

    def admit(self, group):
        with self.guard:
            t = monotonic()
            q = self.hits[group]
            while q and t-q[0] >= 60:
                q.popleft()
            if len(q) >= CAPS[group]:
                return False
            q.append(t)
            return True


def group_for(method, path):
    if method == "POST":
        return POST.get(path,"denied")
    if method in ("GET","HEAD"):
        if path in HEALTH:
            return "health"
        if path in READ or re.fullmatch(r"/api/v1/customers/C[0-9]{4}",path):
            return "read"
        if path.startswith("/static/") and path[8:] in ASSETS:
            return "static"
    return "denied"


def build_app(directory, *, port=8051, https_host=None, local_check=False):
    if not 1024 <= port <= 65535 or local_check == (https_host is not None):
        raise ValueError
    if not local_check and not HOST.fullmatch(https_host):
        raise ValueError
    root = volume.check(directory)
    if (root / volume.BACKUP).exists():
        raise ValueError
    host = "127.0.0.1" if local_check else https_host
    origin = f"http://127.0.0.1:{port}" if local_check else "https://"+host
    app = create_app(simulation_db=root / volume.ACTIONS, read_only_demo=True)
    app.config.update(TRUSTED_HOSTS=[host], SNAPSHOT_DIR=root, DEBUG=False,
                      TESTING=False, PROPAGATE_EXCEPTIONS=False)
    limits = RollingLimits()

    @app.before_request
    def restrict():
        g.started = monotonic()
        g.group = group_for(request.method, request.path)
        if not limits.admit(g.group):
            return {"error":"busy"},429,{"Retry-After":"60"}
        if (request.host_url.rstrip("/") != origin or request.remote_addr != "127.0.0.1"
                or g.group=="denied" or request.headers.get("Sec-Fetch-Site")=="cross-site"
                or request.headers.get("Origin",origin) != origin):
            return {"error":"forbidden"},403
        if request.query_string and request.path != "/api/v1/customers":
            return {"error":"invalid_query"},400
        if request.method == "POST":
            if request.headers.get("Origin") != origin:
                return {"error":"forbidden"},403
        if request.path == "/api/v1/ready":
            try:
                volume.check(root)
                for name in history.PINS:
                    if name != history.DB:
                        history.verified(name)
                if not app.extensions.get("policy_ready"):
                    raise ValueError
            except Exception:
                return {"error":"demo_unavailable"},503

    @app.after_request
    def finish(response):
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        if hasattr(g,"started"):
            AUDIT.info("group=%s status=%d ms=%.2f",g.group,response.status_code,
                       (monotonic()-g.started)*1000)
        return response
    return app


def serve(directory, *, port=8051, https_host=None, local_check=False):
    from waitress import create_server
    # Suppress request lines, parser error details and exception traces.
    logging.basicConfig(level=logging.CRITICAL,format="%(message)s",force=True)
    logging.getLogger("waitress").disabled = True
    logging.getLogger("waitress").propagate = False
    logging.getLogger("waitress").addHandler(logging.NullHandler())
    AUDIT.setLevel(logging.INFO)
    app = build_app(directory,port=port,https_host=https_host,local_check=local_check)
    proxy = {} if local_check else dict(trusted_proxy="127.0.0.1", trusted_proxy_count=1,
                                      trusted_proxy_headers={"x-forwarded-proto"})
    server = create_server(app,host="127.0.0.1",port=port,threads=4,connection_limit=32,
                           backlog=32,channel_timeout=20,cleanup_interval=5,
                           max_request_body_size=8192,max_request_header_size=8192,
                           expose_tracebacks=False,log_socket_errors=False,ident="demo",
                           clear_untrusted_proxy_headers=True,log_untrusted_proxy_headers=False,
                           **proxy)
    print("Read-only demo listening on loopback",getpid(),flush=True)
    try:
        server.run()
    finally:
        server.close()


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--volume",required=True,type=Path)
    p.add_argument("--port",type=int,default=8051)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local-check",action="store_true")
    mode.add_argument("--https-host")
    args = p.parse_args()
    try:
        serve(args.volume,port=args.port,https_host=args.https_host,local_check=args.local_check)
    except Exception:
        p.exit(1,"Demo unavailable. Check pinned dependencies, configuration, volume and port.\n")


if __name__ == "__main__":
    main()
