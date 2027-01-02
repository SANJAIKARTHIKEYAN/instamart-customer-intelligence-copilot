"""Offline tests for the standalone Render demo; no external hosts or ledgers."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from . import history, production, render_demo
SAMPLE = Path(__file__).with_name("example.json").read_bytes()

BROWSER = "https://synthetic-review.onrender.com"


class RenderDemoTests(TestCase):
    def setUp(self):
        self.app = render_demo.build_app(render_host="synthetic-review.onrender.com")
        self.client = self.app.test_client()

    def call(self, path, *, method="GET", headers=None, **payload):
        return self.client.open(path, method=method, headers=headers, base_url=BROWSER, **payload)

    def test_presets_are_exact_and_only_accepted_input(self):
        self.assertEqual(self.call("/api/v1/schema").json, {"presets": ["occasional", "frequent"]})
        h = {"Origin": BROWSER}
        for name, label, p in (("occasional", 1, .6120843761249677),
                               ("frequent", 0, .31630736834294526)):
            r = self.call("/api/v1/predict", method="POST", json={"preset": name}, headers=h)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json, {"predicted_lapsed": label, "lapse_probability": p})
        self.assertEqual(self.call("/api/v1/predict", method="POST", headers=h,
                                   data=SAMPLE, content_type="application/json").status_code, 422)
        self.assertEqual(self.call("/api/v1/predict", method="POST", headers=h,
                                   json={"preset": "frequent", "profile": {}}).status_code, 422)

    def test_no_ledger_and_fixed_local_workflows(self):
        with patch("portfolio.support.record", side_effect=AssertionError("unexpected state write")) as ledger:
            self.assertEqual(self.call("/api/v1/ready").status_code, 200)
            self.assertNotIn("/api/v1/refund", [r.rule for r in self.app.url_map.iter_rules()])
            self.assertEqual(self.call("/api/v1/refund", method="POST", headers={"Origin": BROWSER},
                                       json={"fixture": "late"}).status_code, 403)
            self.assertEqual(self.call("/api/v1/customers?q=Pune").status_code, 400)
            self.assertEqual(self.call("/api/v1/customers?city=Pune&page=2").json["total"], 227)
            self.assertEqual(self.call("/api/v1/summary").json["customers"], 1200)
            for path, body in (("policy", {"question_id": "refund"}), ("triage", {"fixture": "security"})):
                r = self.call("/api/v1/" + path, method="POST", headers={"Origin": BROWSER}, json=body)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json["mode"], "local")
            ledger.assert_not_called()
        self.assertEqual(self.app.config["SNAPSHOT_DIR"], history.ROOT / "data")

    def test_origin_host_proxy_and_headers(self):
        for headers in ({}, {"Origin": "https://elsewhere.invalid"},
                        {"Origin": BROWSER, "Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.call("/api/v1/predict", method="POST", headers=headers,
                                       json={"preset": "frequent"}).status_code, 403)
        r = self.client.get("/", base_url="https://elsewhere.invalid",
                            headers={"X-Forwarded-Host": "synthetic-review.onrender.com"})
        self.assertIn(r.status_code, (400, 403))
        r = self.call("/")
        self.assertEqual(r.headers["Strict-Transport-Security"], "max-age=86400")
        self.assertNotIn("Access-Control-Allow-Origin", r.headers)

    def test_artifact_readiness_and_caps(self):
        with patch("portfolio.render_demo.history.verified", side_effect=ValueError):
            self.assertEqual(self.call("/api/v1/ready").status_code, 503)
        with patch.dict(production.CAPS, {"read": 1}):
            self.assertEqual(self.call("/api/v1/schema").status_code, 200)
            self.assertEqual(self.call("/api/v1/schema").status_code, 429)
        with self.assertRaises(ValueError):
            render_demo.build_app(render_host="elsewhere.invalid")

    def test_external_top_level_public_navigation(self):
        nav = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate",
               "Sec-Fetch-Dest": "document"}
        for path in ("/", "/analytics"):
            with self.subTest(path=path):
                r = self.call(path, headers=nav)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.headers["X-Frame-Options"], "DENY")
                self.assertIn("frame-ancestors 'none'", r.headers["Content-Security-Policy"])
                self.assertNotIn("Access-Control-Allow-Origin", r.headers)

    def test_external_navigation_exception_does_not_extend_to_other_requests(self):
        nav = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate",
               "Sec-Fetch-Dest": "document"}
        for path in ("/api/v1/schema", "/api/v1/ready", "/static/dashboard.js"):
            self.assertEqual(self.call(path, headers=nav).status_code, 403)
        for path in ("/", "/analytics"):
            self.assertEqual(self.call(path, headers={**nav, "Sec-Fetch-Dest": "iframe"}).status_code, 403)
            self.assertEqual(self.call(path, headers={**nav, "Sec-Fetch-Mode": "cors"}).status_code, 403)
            self.assertEqual(self.call(path, headers={**nav, "Origin": "https://elsewhere.invalid"}).status_code, 403)
            self.assertEqual(self.call(path, headers=nav, method="HEAD").status_code, 403)
            self.assertEqual(self.call(path, headers=nav, method="POST").status_code, 403)
        for path, body in (("predict", {"preset": "frequent"}), ("policy", {"question_id": "refund"}),
                           ("triage", {"fixture": "security"}), ("refund", {"fixture": "late"})):
            for origin in (BROWSER, "https://elsewhere.invalid"):
                self.assertEqual(self.call("/api/v1/" + path, method="POST", json=body,
                                           headers={**nav, "Origin": origin}).status_code, 403)
        wrong_host = self.client.get("/", base_url="https://elsewhere.invalid", headers=nav)
        self.assertIn(wrong_host.status_code, (400, 403))

    def test_public_dashboard_and_return_population(self):
        for url in ("/", "/analytics"):
            html = self.call(url).get_data(as_text=True)
            self.assertIn("Customer Intelligence", html)
            self.assertIn("Support Copilot", html)
            self.assertNotIn("Model evaluation", html)
            self.assertIn('max="1156" value="713"', html)
            self.assertIn('Lapsed · 443', html)
            self.assertIn("61.68%", html)
            self.assertIn("38.32%", html)
            self.assertEqual(html.count("data-preset="), 2)
        for asset in ("public.js", "public.css"):
            response = self.call("/static/" + asset)
            self.assertEqual(response.status_code, 200)
            response.close()
        self.assertEqual(self.call("/static/unknown.js").status_code, 403)
        self.assertEqual(self.call("/api/v1/retention").json["premium_test_count"], 40)

    def test_fresh_jade_keeps_public_controls_and_observed_values(self):
        for url in ("/", "/analytics"):
            response = self.call(url)
            html = response.get_data(as_text=True)
            self.assertIn('class="jade-public"', html)
            self.assertIn('class="jade-waves"', html)
            self.assertIn('role="switch" aria-label="Animation and background motion"', html)
            self.assertIn('id="jade-navigation"', html)
            self.assertIn('id="jade-nav-toggle"', html)
            self.assertIn('aria-controls="jade-navigation"', html)
            self.assertIn('id="jade-nav-close"', html)
            for view in ("overview", "compare", "customers", "segments", "retention", "support"):
                self.assertIn(f'href="#{view}"', html)
            self.assertNotIn("Model evaluation", html)
            self.assertIn('max="1156" value="713"', html)
            self.assertIn('max="1156" value="443"', html)
            self.assertEqual(html.count("data-preset="), 2)
            self.assertEqual(response.status_code, 200)

    def test_support_choices(self):
        for key in ("refund", "delivery", "payment", "privacy", "escalation", "scope"):
            result = self.call("/api/v1/policy", method="POST", headers={"Origin": BROWSER},
                               json={"question_id": key}).json
            self.assertEqual(result["status"], "unsupported" if key == "scope" else "supported")
            self.assertEqual(len(result["sources"]), 0 if key == "scope" else 1)
        for key, route in (("charge", "support_queue"), ("delay", "premium_desk"),
                           ("security", "security_team"), ("login", "support_queue")):
            result = self.call("/api/v1/triage", method="POST", headers={"Origin": BROWSER},
                               json={"fixture": key}).json
            self.assertEqual(result["route"], route)
            self.assertEqual(result["priority"], "NORMAL" if route == "support_queue" else "HIGH")
