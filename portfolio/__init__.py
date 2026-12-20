"""Local synthetic lapse demo."""
import json
from pathlib import Path
from flask import Flask, request, render_template
from werkzeug.exceptions import HTTPException

from .analytics import views, public_dashboard
from .capacity import Capacity
from .support import CASES, TICKETS, STATE, support_routes
from .policy import Local, QUESTIONS, policy_routes
from .inference import load_model, predict, validate, SCHEMA


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def create_app(*, policy_provider=None, simulation_db=STATE, capacity=None, read_only_demo=False):
    app = Flask(__name__, static_folder="static")
    app.config.update(MAX_CONTENT_LENGTH=4096, TRUSTED_HOSTS=["localhost", "127.0.0.1"],
                      DEBUG=False, READ_ONLY_DEMO=read_only_demo)
    presets = {}
    if read_only_demo:
        sample = json.loads(Path(__file__).with_name("example.json").read_text("utf-8"))
        presets = {"occasional":sample, "frequent":dict(sample, frequency=20, recency=1)}
        if not all(validate(profile) for profile in presets.values()):
            raise ValueError("Invalid synthetic fixtures")
        app.config["SHOPPER_PRESETS"] = presets
    provider = Local() if policy_provider is None else policy_provider
    capacity = capacity or Capacity()
    app.register_blueprint(policy_routes(provider, capacity))
    app.register_blueprint(support_routes(provider, capacity, simulation_db, read_only=read_only_demo))
    app.register_blueprint(views)
    try:
        model = load_model()
    except Exception:
        model = None
        app.logger.error("Lapse model unavailable")

    @app.errorhandler(HTTPException)
    def http_error(error):
        response = error.get_response()
        response.set_data(json.dumps({"error": {
            400: "bad_request", 404: "not_found", 405: "method_not_allowed",
            413: "payload_too_large"
        }.get(error.code, "request_failed")}))
        response.content_type = "application/json"
        return response

    @app.errorhandler(Exception)
    def unexpected(_error):
        app.logger.error("Request failed")
        return {"error": "internal_error"}, 500

    @app.after_request
    def private(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/")
    def dashboard():
        if read_only_demo:
            return public_dashboard()
        example = None if read_only_demo else json.loads(Path(__file__).with_name("example.json").read_text("utf-8"))
        return render_template("dashboard.html", example=example, presets=presets, policy_mode=provider.mode,
                               questions={k: v[0] for k, v in QUESTIONS.items()},
                               tickets={k: v[0] for k, v in TICKETS.items()},
                               cases={k: v.label for k, v in CASES.items()})

    @app.get("/api/v1/live")
    def live():
        return {"status": "live"}

    @app.get("/api/v1/ready")
    def ready():
        if model is None:
            return {"error": "model_unavailable"}, 503
        return {"status": "ready"}

    @app.get("/api/v1/schema")
    def schema():
        if read_only_demo:
            return {"presets": list(presets)}
        return {"features": SCHEMA}

    @app.post("/api/v1/predict")
    def score():
        if request.content_length is not None and request.content_length > 4096:
            return {"error": "payload_too_large"}, 413
        if request.mimetype != "application/json":
            return {"error": "json_required"}, 415
        try:
            row = json.loads(request.get_data().decode("utf-8"), object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            return {"error": "invalid_json"}, 400
        if read_only_demo:
            if (request.query_string or type(row) is not dict or row.keys() != {"preset"}
                    or type(row["preset"]) is not str or row["preset"] not in presets):
                return {"error":"invalid_preset"}, 422
            row = presets[row["preset"]]
        if not validate(row):
            return {"error": "invalid_features"}, 422
        if model is None:
            return {"error": "model_unavailable"}, 503
        return predict(model, row)

    return app
