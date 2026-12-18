"""Curated synthetic policy lookup, independent of the customer profile."""
import csv
import hashlib
import io
import json
from collections import deque
from threading import Lock
from time import monotonic

from flask import Blueprint, request
from src.part_d.retrieval import CHUNKS_FILE, PolicyRetriever
from .gemini import unique_object, ProviderUnavailable
from .capacity import Busy

CHUNKS_DIGEST = "550d9c7718f50be8f214ce952f85031a33b164aec166ff9f872858cc940bbd5c"
# Question, expected document and reviewed verbatim evidence. Never send the answer key.
QUESTIONS = {
    "refund": ("When must a refund request be raised?", "refund_policy.txt",
               "A refund request must be raised within 7 days of the delivery date."),
    "delivery": ("What is the standard delivery time?", "delivery_policy.txt",
                 "Standard delivery is promised within 30 minutes of order confirmation in all supported cities."),
    "payment": ("What is the cash on delivery limit?", "payment_policy.txt",
                "Cash on delivery is available only for orders up to INR 2500."),
    "privacy": ("When are delivery addresses deleted?", "privacy_policy.txt",
                "Delivery addresses are deleted from active systems 180 days after the last order."),
    "escalation": ("When must the assistant hand a case to a human agent?", "escalation_policy.txt",
                   "If an automated assistant cannot resolve a ticket within 6 steps, it must hand the case to a human agent with a short summary."),
    "scope": ("Are international orders supported?", None, None),
}


def trusted_index():
    raw = CHUNKS_FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHUNKS_DIGEST:
        raise ValueError
    index = PolicyRetriever().fit()
    expected = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if index.chunks.astype(str).to_dict("records") != expected:
        raise ValueError
    return index


class Local:
    mode = "local"

    def select(self, question, passages):
        source, quote = next((s, q) for text, s, q in QUESTIONS.values() if question == text)
        return next({"source_id": p["source_id"], "quote": quote} for p in passages
                    if p["source"] == source and quote in p["text"])


def lookup(index, provider, key):
    question, source, quote = QUESTIONS[key]
    unsupported = {"mode": provider.mode, "status": "unsupported", "sources": [],
                   "answer": "The available synthetic policies do not support an answer."}
    if not source:
        return unsupported
    hits = index.retrieve(question, k=3)
    passages = [{"source_id": f"S{i}", "source": hit["source"], "text": hit["text"]}
                for i, hit in enumerate(hits, 1)]
    evidence = {p["source_id"]: p for p in passages
                if p["source"] == source and quote in p["text"]}
    if not evidence:
        return unsupported
    result = provider.select(question, passages)
    if result == {"source_id": None, "quote": None}:
        return unsupported
    if result["source_id"] not in evidence or result["quote"] != quote:
        raise ValueError
    # Emit only local constants and the matched local passage reference.
    return {"mode": provider.mode, "status": "supported", "answer": quote,
            "sources": [{"id": result["source_id"], "document": source}]}


def policy_routes(provider, capacity):
    blueprint = Blueprint("policy", __name__)
    try:
        index = trusted_index()
    except Exception:
        index = None
    lock = Lock()
    attempts = deque()

    @blueprint.record_once
    def policy_health(state):
        state.app.extensions["policy_ready"] = index is not None

    @blueprint.post("/api/v1/policy")
    def policy_answer():
        if request.mimetype != "application/json":
            return {"error": "json_required"}, 415
        if request.query_string:
            return {"error": "invalid_question"}, 422
        if request.content_length is None or request.content_length > 256:
            return {"error": "payload_too_large"}, 413
        try:
            data = json.loads(request.get_data().decode("utf-8"), object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            return {"error": "invalid_json"}, 400
        if (type(data) is not dict or data.keys() != {"question_id"}
                or type(data["question_id"]) is not str or data["question_id"] not in QUESTIONS):
            return {"error": "invalid_question"}, 422
        if index is None:
            return {"error": "policy_unavailable"}, 503
        if not lock.acquire(blocking=False):
            return {"error": "policy_busy"}, 429
        try:
            now = monotonic()
            while attempts and attempts[0] <= now - 60:
                attempts.popleft()
            if len(attempts) >= 6:
                return {"error": "policy_busy"}, 429
            attempts.append(now)
            key = data["question_id"]
            if provider.mode == "local":
                return lookup(index, provider, key)
            try:
                return capacity.run(lambda _: lookup(index, provider, key))
            except (OSError, ProviderUnavailable) as failure:
                reason = "timeout" if isinstance(failure, TimeoutError) else "unavailable"
                return {**lookup(index, Local(), key), "fallback": reason}
        except Busy:
            return {"error": "policy_busy"}, 429
        except Exception:
            return {"error": "policy_unavailable"}, 503
        finally:
            lock.release()

    return blueprint
