"""Read-only, synthetic April–September snapshot. No provider imports."""
import csv
import hashlib
import io
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from flask import current_app, has_app_context

ROOT = Path(__file__).resolve().parents[1]
DB = "data/instamart.db"
SEGMENTS = "outputs/customer_segments.csv"
RETENTION = "outputs/retention_list.csv"
METRICS = "outputs/part_b/lapse_metrics.json"
PREDICTIONS = "outputs/part_b/lapse_test_predictions.csv"
PINS = {
    DB: "c4351c04674ea195362a2183ff7a62ac16ae89931532124c336a287f72593dd8",
    SEGMENTS: "b2207003867dbb3fad8efb64f4173b29856d66ee74914a0e995496e0af9015ef",
    RETENTION: "dbb94eb69258077a272d0bece75cc5e4b9a965f0dd66dda8beade5b961e1781a",
    METRICS: "750213733ab73d58e5dc116f39537226a0a42e8f50dee9e01da7c61bf8437326",
    PREDICTIONS: "3b48efdf674d1709e84de6c9647820cd2656ad3393d8f434d3e17350995bb10b",
}
ORDERS = {"from": "2025-04-01", "through": "2025-09-30"}
LABEL = {"from": "2025-09-01", "through": "2025-09-30"}
SORT = {"id": "customer_id", "city": "city, customer_id"}
CITIES = ("Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune")


def artifact(name):
    if name == DB and has_app_context() and current_app.config.get("READ_ONLY_DEMO"):
        folder = current_app.config["SNAPSHOT_DIR"]
        if folder.resolve() != folder:
            raise ValueError
        return folder, folder / "instamart.db"
    return ROOT, ROOT / name


def verified(name):
    root, path = artifact(name)
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError
    return data


def rows(name):
    return csv.DictReader(io.StringIO(verified(name).decode("utf-8-sig")))


@contextmanager
def database():
    verified(DB)
    uri = artifact(DB)[1].as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.row_factory = sqlite3.Row
        yield db


# Aggregate integer paise before converting to INR.
REVENUE = "SUM(CAST(ROUND(order_amount * 100) AS INTEGER)) / 100.0"


def summary():
    with database() as db:
        counts = db.execute("""
            SELECT (SELECT COUNT(*) FROM customers) customers,
                   (SELECT COUNT(*) FROM products) products, COUNT(*) orders
            FROM orders
        """).fetchone()
        totals = db.execute(f"""
            SELECT COUNT(*) completed, COUNT(DISTINCT customer_id) buyers,
                   {REVENUE} revenue_inr FROM orders WHERE status = ?
        """, ("completed",)).fetchone()
        return {**counts, **totals, "order_window": ORDERS}


def analytics():
    with database() as db:
        monthly = db.execute(f"""
            SELECT substr(order_ts,1,7) month, COUNT(*) completed,
                   COUNT(DISTINCT customer_id) buyers, {REVENUE} revenue_inr
            FROM orders WHERE status = ? GROUP BY month ORDER BY month
        """, ("completed",)).fetchall()
        cities = db.execute(f"""
            SELECT c.city, COUNT(DISTINCT c.customer_id) customers,
                   COUNT(DISTINCT o.customer_id) buyers, COUNT(o.order_id) completed,
                   {REVENUE} revenue_inr
            FROM customers c LEFT JOIN orders o
              ON c.customer_id = o.customer_id AND o.status = ?
            GROUP BY c.city ORDER BY revenue_inr DESC, c.city
        """, ("completed",)).fetchall()
        categories = db.execute(f"""
            SELECT p.category, COUNT(*) completed, {REVENUE} revenue_inr
            FROM orders o JOIN products p ON p.product_id = o.product_id
            WHERE o.status = ? GROUP BY p.category ORDER BY revenue_inr DESC, p.category
        """, ("completed",)).fetchall()
    return {"order_window": ORDERS, "months": list(map(dict, monthly)),
            "cities": list(map(dict, cities)), "categories": list(map(dict, categories))}


def rfm():
    return {r["customer_id"]: {
        "recency_days": int(r["recency"]), "frequency": int(r["frequency"]),
        "monetary_inr": float(r["monetary"]), "segment_id": int(r["segment_id"]),
        "segment": r["segment_name"], "premium": r["is_premium"] == "True"
    } for r in rows(SEGMENTS)}


def customers(q, city, sort, page, size):
    predicate = """WHERE (instr(lower(customer_id), lower(?)) > 0
                         OR instr(lower(city), lower(?)) > 0) AND (? = '' OR city = ?)"""
    params = (q, q, city, city)
    with database() as db:
        total = db.execute("SELECT COUNT(*) FROM customers " + predicate, params).fetchone()[0]
        result = db.execute(f"""
            SELECT customer_id, city FROM customers {predicate}
            ORDER BY {SORT[sort]} LIMIT ? OFFSET ?
        """, (*params, size, (page-1)*size)).fetchall()
    profiles = rfm()
    return {"page": page, "size": size, "total": total, "order_window": ORDERS,
            "items": [{**row, "segment": profiles.get(row["customer_id"], {}).get("segment")}
                      for row in result]}


def detail(customer_id):
    with database() as db:
        row = db.execute("""
            SELECT customer_id, city, signup_date FROM customers WHERE customer_id = ?
        """, (customer_id,)).fetchone()
        if row is None:
            return None
        counts = db.execute("""
            SELECT COUNT(*) orders, COUNT(CASE WHEN status = 'completed' THEN 1 END) completed,
                   MAX(CASE WHEN status = 'completed' THEN date(order_ts) END) last_completed
            FROM orders WHERE customer_id = ?
        """, (customer_id,)).fetchone()
    return {**row, **counts, "order_window": ORDERS, "as_of": "2025-10-01",
            "rfm": rfm().get(customer_id)}


def segments():
    profiles = rfm()
    groups = []
    for code in sorted({r["segment_id"] for r in profiles.values()}):
        group = [r for r in profiles.values() if r["segment_id"] == code]
        means = {"mean_" + k: round(sum(r[k] for r in group)/len(group), 2)
                 for k in ("recency_days", "frequency", "monetary_inr")}
        groups.append({"segment_id": code, "segment": group[0]["segment"],
                       "premium": group[0]["premium"], "customers": len(group), **means})
    return {"as_of": "2025-10-01", "order_window": ORDERS, "eligible": len(profiles),
            "k": len(groups), "groups": groups}


def retention():
    scores = json.loads(verified(METRICS))["retention_evaluation"]
    items = [{"customer_id": r["customer_id"], "lapse_probability": float(r["lapse_probability"]),
              "actually_lapsed": int(r["actually_lapsed"])} for r in rows(RETENTION)]
    return {"label_window": LABEL, "premium_window": ORDERS, "retrospective": True,
            "items": items, "hits": sum(r["actually_lapsed"] for r in items),
            **{k: scores[k] for k in ("premium_test_count", "premium_test_lapses",
                                      "premium_lapse_rate", "precision_at_10", "recall_at_10")}}


def evaluation():
    report = json.loads(verified(METRICS))
    metrics = report["selected_test_metrics"]
    return {"model": report["selected_model"], "holdout": sum(1 for _ in rows(PREDICTIONS)),
            "feature_cutoff_exclusive": "2025-09-01", "label_window": LABEL,
            "positive_class": 1, "previously_examined": report["test_set_previously_examined"],
            **{k: metrics[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc",
                                      "confusion_matrix")}}
