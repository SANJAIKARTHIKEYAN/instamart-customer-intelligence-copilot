"""Offline tests for the read-only WSGI profile. No public listener."""
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
import json
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from . import production, volume
from .support import CASES, record

HOST = "http://127.0.0.1:8051"
SAMPLE = Path(__file__).with_name("example.json").read_bytes()
EXPECTED = {"predicted_lapsed": 1, "lapse_probability": 0.6120843761249677}


class DeploymentTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = (Path("reports/phase5/tests") / uuid4().hex).resolve()
        cls.home.mkdir(parents=True)
        cls.root = volume.init(cls.home / "valid")
        cls.app = production.build_app(cls.root,local_check=True)
        cls.client = cls.app.test_client()

    def send(self,path,method="GET",**kwargs):
        return self.client.open(path,base_url=HOST,method=method,**kwargs)

    def test_routes_closed(self):
        self.assertFalse(self.app.debug)
        self.assertNotIn("/api/v1/refund",[r.rule for r in self.app.url_map.iter_rules()])
        before = volume.inventory(self.root)
        for path in ("/admin","/debug","/reports/private","/api/v1/refund","/static/other.txt",
                     "/api/v1/metrics","/volume/actions.sqlite3"):
            for method in ("GET","POST","DELETE","PUT","OPTIONS"):
                self.assertEqual(self.send(path,method).status_code,403)
        self.assertEqual(volume.inventory(self.root),before)
        self.assertNotIn(b'Refund simulator',self.send("/").data)
        self.assertIn(b'Read-only demo',self.send("/").data)

    def test_only_synthetic_same_origin(self):
        for origin in (None,"null","https://other.invalid",HOST+"/"):
            headers = {"Origin":origin} if origin else {}
            self.assertEqual(self.send("/api/v1/predict","POST",headers=headers,data=SAMPLE,
                                       content_type="application/json").status_code,403)
        self.assertEqual(self.send("/",headers={"Sec-Fetch-Site":"cross-site"}).status_code,403)
        self.assertEqual(self.send("/api/v1/predict","POST",headers={"Origin":HOST},data=b'{"preset":"occasional"}',
                                   content_type="application/json").json,EXPECTED)
        with patch("portfolio.gemini.Gemini.generate",side_effect=AssertionError) as provider:
            res = self.send("/api/v1/policy","POST",headers={"Origin":HOST},json={"question_id":"refund"})
            self.assertEqual(res.json["mode"],"local")
            provider.assert_not_called()

    def test_prediction_presets_and_development_contract(self):
        self.assertEqual(self.send("/api/v1/schema").json,{"presets":["occasional","frequent"]})
        shell = self.send("/").data
        for token in (b"<input",b"data-example=",b'id="fields"'):
            self.assertNotIn(token,shell)

        select_ids = []

        class SelectParser(HTMLParser):
            def handle_starttag(self, tag, attrs):
                if tag == "select":
                    select_ids.append([value for name, value in attrs if name == "id"])

        parser = SelectParser()
        parser.feed(shell.decode("utf-8"))
        parser.close()
        self.assertCountEqual(select_ids, [["city"], ["sort"], ["policy"], ["triage"]])
        dev = production.create_app().test_client()
        self.assertIn(b'id="fields"',dev.get("/").data)
        self.assertIn("features",dev.get("/api/v1/schema").json)
        for key,values,label in [("occasional",{},1),("frequent",{"frequency":20,"recency":1},0)]:
            row = dict(json.loads(SAMPLE),**values)
            expected = dev.post("/api/v1/predict",json=row)
            self.assertEqual(expected.json["predicted_lapsed"],label)
            response = self.send("/api/v1/predict","POST",headers={"Origin":HOST},json={"preset":key})
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json,expected.json)
            self.assertEqual(dev.post("/api/v1/predict",json={"preset":key}).status_code,422)
        self.assertEqual(dev.get("/api/v1/customers?q=c0001").json["total"],1)

    def test_demo_rejects_profiles_before_scoring(self):
        with patch("portfolio.predict") as score:
            for row in (json.loads(SAMPLE), {}, [], {"preset":None}, {"preset":True},
                        {"preset":["occasional"]}, {"preset":"Frequent"}, {"preset":"frequent "},
                        {"preset":"private"}, {"preset":"frequent","age":35},
                        {"preset":"occasional","profile":json.loads(SAMPLE)}):
                res=self.send("/api/v1/predict","POST",json=row,headers={"Origin":HOST})
                self.assertEqual((res.status_code,res.json),(422,{"error":"invalid_preset"}))
            self.assertEqual(self.send("/api/v1/predict","POST",headers={"Origin":HOST},
                data=b'{"preset":"frequent","preset":"occasional"}',content_type="application/json").status_code,400)
            self.assertEqual(self.send("/api/v1/predict?q=private","POST",headers={"Origin":HOST},
                                        json={"preset":"frequent"}).status_code,400)
            score.assert_not_called()

    def test_restricted_directory(self):
        self.assertNotIn(b'id="q"',self.send("/analytics").data)
        with patch("portfolio.history.customers") as lookup:
            for term in ("q=", "q=Pune","%71=c0001","q=x&q=y","city=Pune&q=private",
                         "city=unknown","city=Pune&city=Mumbai","page=1201","sort=name","size=51"):
                self.assertEqual(self.send("/api/v1/customers?"+term).status_code,400)
            lookup.assert_not_called()
        pages = [self.send(f"/api/v1/customers?city=Pune&sort=city&page={i}&size=5").json
                 for i in (1,2)]
        self.assertTrue(all(x["total"]==227 and len(x["items"])==5 for x in pages))
        items = pages[0]["items"] + pages[1]["items"]
        self.assertTrue(all(x["city"]=="Pune" for x in items))
        ids = [x["customer_id"] for x in items]
        self.assertEqual(ids,sorted(set(ids)))

    def test_restricted_proxy(self):
        app = production.build_app(self.root,https_host="demo.invalid")
        c = app.test_client()
        self.assertEqual(c.get("/",base_url="https://demo.invalid").status_code,200)
        self.assertEqual(c.get("/",base_url="http://demo.invalid").status_code,403)
        self.assertEqual(c.get("/",base_url="https://demo.invalid",
                               environ_overrides={"REMOTE_ADDR":"192.0.2.4"}).status_code,403)
        for config in ({},{"https_host":"*"},{"https_host":"demo.invalid","local_check":True},
                       {"https_host":"localhost"},{"local_check":True,"port":0}):
            with self.assertRaises(ValueError):
                production.build_app(self.root,**config)

    def test_concurrent_limits_and_expiry(self):
        buckets = production.RollingLimits()
        with patch("portfolio.production.monotonic",return_value=20):
            with ThreadPoolExecutor(max_workers=12) as pool:
                self.assertEqual(sum(pool.map(buckets.admit,["predict"]*100)),60)
            self.assertTrue(buckets.admit("health"))
        with patch("portfolio.production.monotonic",return_value=79.999):
            self.assertFalse(buckets.admit("predict"))
        with patch("portfolio.production.monotonic",return_value=80):
            self.assertTrue(buckets.admit("predict"))

    def test_storage_failures(self):
        with self.assertRaises(ValueError):
            volume.check(Path("relative"))
        with self.assertRaises(ValueError):
            production.build_app(self.home/"missing",local_check=True)
        self.assertFalse((self.home/"missing").exists())
        p = volume.init(self.home/"corrupt")
        app = production.build_app(p,local_check=True)
        client = app.test_client()
        (p/volume.SNAPSHOT).write_bytes(b"corrupt test copy")
        for path in ("/api/v1/ready","/api/v1/summary"):
            self.assertEqual(client.get(path,base_url=HOST).status_code,503)
        self.assertEqual(client.get("/api/v1/live",base_url=HOST).status_code,200)
        with self.assertRaises(ValueError):
            production.build_app(p,local_check=True)

    def test_backup_rollback_integrity(self):
        p = volume.init(self.home/"source")
        self.assertTrue(record(p/volume.ACTIONS,CASES["late"],"issued"))
        backup = volume.copy_generation(p,self.home/"backup")
        with self.assertRaises(ValueError):
            production.build_app(backup,local_check=True)
        with self.assertRaises(FileExistsError):
            volume.copy_generation(backup,p,restore=True)
        dest = volume.copy_generation(backup,self.home/"restore",restore=True)
        self.assertFalse(record(dest/volume.ACTIONS,CASES["late"],"issued"))
        (backup/volume.BACKUP).write_text("{}")
        with self.assertRaises(ValueError):
            volume.copy_generation(backup,self.home/"rejected",restore=True)
        self.assertFalse((self.home/"rejected").exists())

    def test_safe_log_and_headers(self):
        with self.assertLogs("portfolio.access",level="INFO") as captured:
            res = self.send("/api/v1/customers?q=sentinel")
        self.assertEqual(res.status_code,400)
        self.assertNotIn("sentinel",str(captured.output))
        self.assertIn("group=read status=400",str(captured.output))
        self.assertEqual(res.headers["Cross-Origin-Resource-Policy"],"same-origin")
        self.assertNotIn("Access-Control-Allow-Origin",res.headers)
