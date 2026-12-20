"""Bounded request contract for the historical dashboard."""
import re
import sqlite3

from flask import Blueprint, current_app, render_template, request
from . import history
from .policy import QUESTIONS
from .support import TICKETS

views = Blueprint("analytics", __name__)


def september_cohort():
    """Count unique prior buyers, independently of the Premium test ranking."""
    with history.database() as db:
        row = db.execute("""
            WITH flags AS (
                SELECT customer_id, MAX(order_ts < ?) AS prior,
                       MAX(order_ts >= ? AND order_ts < ?) AS returned
                FROM orders WHERE status = 'completed'
                GROUP BY customer_id
            )
            SELECT COUNT(*) AS eligible, COALESCE(SUM(returned), 0) AS returned
            FROM flags WHERE prior = 1
        """, (history.LABEL["from"], history.LABEL["from"], "2025-10-01")).fetchone()
    return dict(row)


def public_dashboard():
    try:
        cohort = september_cohort()
    except (OSError, sqlite3.Error, ValueError):
        cohort = None
    return render_template("public.html", cities=history.CITIES, cohort=cohort,
                           profiles=current_app.config["SHOPPER_PRESETS"],
                           questions=QUESTIONS, tickets=TICKETS)


@views.get("/analytics")
def page():
    if current_app.config["READ_ONLY_DEMO"]:
        return public_dashboard()
    return render_template("analytics.html", cities=history.CITIES)


@views.before_request
def validate_query():
    if request.endpoint == "analytics.listing":
        allowed = {"city", "sort", "page", "size"}
        if not current_app.config.get("READ_ONLY_DEMO"):
            allowed.add("q")
        if (len(request.query_string) > 256
                or set(request.args) - allowed
                or any(len(values) != 1 for _, values in request.args.lists())):
            return {"error": "invalid_filter"}, 400
    elif request.query_string:
        return {"error": "invalid_filter"}, 400


@views.errorhandler(OSError)
@views.errorhandler(sqlite3.Error)
@views.errorhandler(ValueError)
def unavailable(_error):
    return {"error": "history_unavailable"}, 503


@views.get("/api/v1/customers")
def listing():
    args = request.args
    term, city, sort = args.get("q", ""), args.get("city", ""), args.get("sort", "id")
    page, size = args.get("page", "1"), args.get("size", "10")
    if (not re.fullmatch("[A-Za-z0-9]{0,24}", term)
            or city not in ("", *history.CITIES) or sort not in history.SORT
            or not re.fullmatch("[1-9][0-9]{0,3}", page) or int(page) > 1200
            or not re.fullmatch("[1-9][0-9]?", size) or int(size) > 50):
        return {"error": "invalid_filter"}, 400
    return history.customers(term, city, sort, int(page), int(size))


@views.get("/api/v1/customers/<customer_id>")
def customer(customer_id):
    if not re.fullmatch("C[0-9]{4}", customer_id):
        return {"error": "invalid_customer"}, 400
    return history.detail(customer_id) or ({"error": "customer_not_found"}, 404)


for resource in (history.summary, history.analytics, history.segments,
                 history.retention, history.evaluation):
    views.add_url_rule("/api/v1/" + resource.__name__, view_func=resource, methods=["GET"])
