"""Independent checks on generated files and safety boundaries."""
import json
import sqlite3
import unittest
from unittest.mock import patch

import pandas as pd

from src.part_a import pipeline as a
from src.part_c.retry_validation import call_with_retry
from src.part_d import refund_tools as tools
from src.part_d.react_agent import run_agent
from src.part_c.routing import route_ticket
from src.part_c.token_budget import validate_model_output


class ArtifactChecks(unittest.TestCase):
    def test_raw_audit_and_sql_checkpoints(self):
        audit = json.loads((a.OUTPUTS / "raw_audit.json").read_text())["reference_audit"]
        self.assertEqual(audit, {
            "raw_orders_rows": 13084, "exact_duplicate_rows": 119,
            "pending_rows": 656, "distinct_order_ids": 12309,
            "non_numeric_order_amounts": 120, "negative_delivery_minutes": 106,
            "blank_delivery_minutes": 2541, "blank_customer_ages": 61,
            "ages_outside_10_100": 6, "distinct_raw_city_spellings": 24,
            "distinct_nonblank_raw_gender_spellings": 10, "blank_customer_genders": 30,
        })
        analysis = json.loads((a.OUTPUTS / "part_a_analysis.json").read_text())
        sql = analysis["sql"]
        self.assertEqual(sql["q6_rank_vs_row_number_differences"], 8)
        self.assertEqual(sql["q2_largest_cell"]["revenue_inr"], 233909.45)
        self.assertEqual(sql["q7_last_cumulative_revenue_inr"], 2998668.80)
        self.assertEqual(analysis["pandas"]["outliers_above_upper_fence"], 897)

    def test_rfm_and_cluster_export(self):
        segments = pd.read_csv(a.OUTPUTS / "customer_segments.csv")
        self.assertEqual(list(segments), ["customer_id", "recency", "frequency", "monetary",
                                         "segment_id", "segment_name", "is_premium"])
        self.assertEqual(segments.customer_id.nunique(), 1175)
        self.assertEqual(segments.recency.median(), 19)
        self.assertEqual(segments.frequency.max(), 33)
        self.assertAlmostEqual(segments.monetary.mean(), 2552.06, places=2)
        groups = segments.groupby("segment_id")
        self.assertEqual(sorted(groups.size()), [138, 182, 419, 436])
        self.assertTrue(segments.is_premium.eq(segments.segment_id.eq(groups.monetary.mean().idxmax())).all())
        quality = pd.read_csv(a.OUTPUTS / "part_b/kmeans_evaluation.csv")
        self.assertEqual(quality.k.tolist(), list(range(2, 9)))
        for row, target in zip(quality.itertuples(), [.465,.445,.526,.480,.482,.416,.412], strict=True):
            self.assertAlmostEqual(row.silhouette_score, target, delta=.01)

    def test_rag_and_safety(self):
        folder = a.OUTPUTS / "part_d"
        chunks = pd.read_csv(folder / "policy_chunks.csv")
        self.assertEqual(len(chunks), 15)
        for source, group in chunks.groupby("source"):
            words = (a.ROOT / "data/policies" / source).read_text(encoding="utf8").split()
            for i, row in enumerate(group.itertuples()):
                self.assertEqual(row.text.split(), words[30*i:30*i+40])
            self.assertEqual(row.end_word, len(words))
        evaluation = pd.read_csv(folder / "rag_evaluation_summary.csv").set_index("mode")
        self.assertEqual(evaluation.loc["with_overlap", "fact_hits"], 12)
        self.assertLess(evaluation.loc["without_overlap", "fact_hits"], 12)
        self.assertTrue(evaluation.fallback_hits.eq(2).all())
        demos = json.loads((folder / "safe_stopping_demo.json").read_text())
        self.assertEqual(demos["timeout"]["llm_calls"], 0)
        self.assertEqual(demos["token_limit"]["status"], "FALLBACK_TOKEN_LIMIT")
        self.assertEqual(demos["max_iterations"]["llm_calls"], 6)

    def test_exam_triage_exports(self):
        segments = pd.read_csv(a.OUTPUTS / "customer_segments.csv").set_index("customer_id")
        for name in ["triage_budget_demo", "triage_results"]:
            tickets = pd.read_csv(a.OUTPUTS / f"{name}.csv", keep_default_na=False)
            self.assertEqual(list(tickets), [
                "ticket_id", "customer_id", "status", "category", "segment_name",
                "priority", "route", "tokens_used",
            ])
            self.assertEqual(tickets.ticket_id.nunique(), 164)
            for row in tickets.itertuples():
                premium = segments.is_premium.get(row.customer_id, False)
                if row.status not in {"classified_keyword", "classified_json"}:
                    expected = ("human_review", "NORMAL")
                elif row.category == "fraud":
                    expected = ("security_team", "HIGH")
                else:
                    expected = ("premium_desk", "HIGH") if premium else ("support_queue", "NORMAL")
                self.assertEqual((row.route, row.priority), expected)
            if name == "triage_budget_demo":
                self.assertGreater((tickets.status == "budget_exhausted").sum(), 0)
        self.assertEqual(route_ticket("classified_json", "fraud", True), ("security_team", "HIGH"))
        self.assertEqual(route_ticket("classified_json", "delivery", False), ("support_queue", "NORMAL"))

    def test_classification_contract(self):
        for prefix, accuracy in [("zero_shot", 85.7), ("few_shot", 100.0)]:
            df = pd.read_csv(a.OUTPUTS / "part_c" / f"{prefix}_results.csv")
            self.assertEqual(df.status.value_counts().to_dict(), {
                "classified_json": 135, "classified_keyword": 12, "flagged_invalid_output": 9,
                "skipped_empty": 4, "flagged_long": 4,
            })
            valid = df[df.status.str.startswith("classified_")]
            self.assertAlmostEqual(valid.category.eq(valid.true_category).mean()*100, accuracy, delta=0.5)
        self.assertEqual(validate_model_output("billing-related")[0], "billing")
        self.assertEqual(validate_model_output('{"category":"other","reason":"billing"}')[2],
                         "flagged_invalid_output")
        log = pd.read_csv(a.OUTPUTS / "triage_retry_log.txt", header=None)
        self.assertEqual(len(log), 19)
        self.assertTrue(log[1].eq(0).all() and log[2].between(.045, .0575).all())

    def test_agent_logs_and_snapshots(self):
        runs = [json.loads(line) for line in (a.OUTPUTS / "agent_runs.jsonl").read_text().splitlines()]
        self.assertEqual([r["scenario_id"] for r in runs], [f"S{i}" for i in range(1, 8)])
        self.assertEqual([r["llm_calls"] for r in runs], [5, 5, 5, 4, 3, 2, 6])
        for run in runs:
            state = json.loads((a.ROOT / "state" / (run["run_id"] + ".json")).read_text())
            self.assertEqual(state["steps"], run["steps"])
            self.assertEqual(state["step_no"], len(run["steps"]))
            self.assertLessEqual(run["tokens_used"], 6000)
            for step, message in zip(run["steps"], state["messages"][2::2], strict=True):
                call = message["tool_calls"][0]
                self.assertEqual(call["name"], step["tool"])
                self.assertEqual(call["arguments"], step["arguments"])

    def test_sqlite_and_clean_exports(self):
        with sqlite3.connect(a.DB_PATH.as_uri() + "?mode=ro", uri=True) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            for table in ("customers", "products", "orders"):
                actual = pd.read_sql_query(f"SELECT * FROM {table}", db)
                expected = pd.read_csv(a.CLEAN / f"{table}.csv")
                pd.testing.assert_frame_equal(actual, expected)
            sql = (a.ROOT / "sql/queries.sql").read_text(encoding="utf8")
            queries = [q for q in sql.split(";") if q.strip()]
            self.assertEqual(len(queries), 7)
            results = [db.execute(q).fetchall() for q in queries]
            self.assertEqual(list(map(len, results)), [30, 30, 11, 25, 550, 1175, 183])
            self.assertAlmostEqual(sum(row[2] for row in results[1]), results[6][-1][2], places=2)

    def test_exact_medians(self):
        customers = a.clean_customers(pd.read_csv(a.RAW / "customers.csv"), impute=False)
        actual = pd.read_csv(a.CLEAN / "customers.csv")
        for city, group in customers.groupby("city"):
            ids = group.loc[group.age.isna(), "customer_id"]
            self.assertTrue(actual.loc[actual.customer_id.isin(ids), "age"].eq(group.age.median()).all())
        products = pd.read_csv(a.CLEAN / "products.csv")
        raw = a.clean_orders(pd.read_csv(a.RAW / "orders.csv"), products, impute=False)
        actual = pd.read_csv(a.CLEAN / "orders.csv").set_index("order_id")
        for _, group in raw[raw.status == "completed"].merge(products).groupby("category"):
            ids = group.loc[group.delivery_minutes.isna(), "order_id"]
            self.assertTrue(actual.loc[ids, "delivery_minutes"].eq(group.delivery_minutes.median()).all())

    def test_block_unsafe_input_before_dispatch(self):
        with patch("mock_llm.chat") as chat:
            for text in [" ", "word " * 401, "test@example.org", "9876543210", "ORD-123456"]:
                with self.assertRaises(ValueError):
                    call_with_retry([{"role": "user", "content": text}], "test", [])
            chat.assert_not_called()

    def test_retry_exhaustion(self):
        import mock_llm
        events = []
        with patch("mock_llm.chat", side_effect=mock_llm.TransientLLMError) as chat, patch("time.sleep"):
            with self.assertRaises(mock_llm.TransientLLMError):
                call_with_retry([{"role": "user", "content": "help"}], "test", events)
            self.assertEqual(chat.call_count, 4)
            self.assertEqual([r["retry_number"] for r in events], [0, 1, 2])
            for n, row in enumerate(events):
                self.assertTrue(0.9 <= row["wait_seconds"] / (0.05 * 2**n) <= 1.15)

    def test_refund_boundaries_without_ledger_writes(self):
        self.assertEqual(tools.calculate_refund(500, 45)["refund_inr"], 0)
        self.assertEqual(tools.calculate_refund(500, 45.5)["refund_inr"], 500)
        with patch.object(tools, "_record_ledger", side_effect=lambda **kw: kw) as ledger:
            for amount in [1000, 1000.01]:
                order = dict(status="completed", order_amount=amount, delivery_minutes=46)
                with patch.object(tools, "get_order", return_value=order):
                    self.assertEqual("error" in tools.issue_refund("demo", amount), amount > 1000)
                    self.assertEqual("error" in tools.escalate_to_human("demo", amount), amount <= 1000)
                    self.assertIn("error", tools.issue_refund("demo", amount - 1))
            self.assertEqual(ledger.call_count, 2)

    def test_resume_matches_uninterrupted_run(self):
        folder = a.OUTPUTS / "part_d"
        runs = [json.loads(s) for s in (folder / "agent_runs.jsonl").read_text().splitlines()]
        original = next(r for r in runs if r["scenario_id"] == "S1")
        resumed = json.loads((folder / "checkpoint_resume_result.json").read_text())
        for key in ["status", "final_answer", "tokens_used", "llm_calls", "executed_tools", "steps"]:
            self.assertEqual(original[key], resumed[key])
        state = json.loads((a.ROOT / "state/S1_checkpoint_demo.json").read_text())
        with patch("mock_llm.chat") as chat:
            stopped = run_agent("", saved_state=state, time_limit_seconds=0)
            self.assertEqual(stopped["status"], "FALLBACK_TIMEOUT")
            chat.assert_not_called()

    def test_prompt_roles_and_fallback(self):
        from src.part_c.ticket_classification import build_classification_messages
        with patch("mock_llm.chat") as chat:
            for few in (False, True):
                messages = build_classification_messages("hello [EMAIL]", few)
                self.assertEqual(messages[1], {"role": "user", "content": "hello [EMAIL]"})
                self.assertIn("CLASSIFY", messages[0]["content"])
                self.assertEqual("EXAMPLES:" in messages[0]["content"], few)
                messages[0]["content"] += " test@example.org"
                with self.assertRaises(ValueError):
                    call_with_retry(messages, "test", [])
            chat.assert_not_called()
        self.assertEqual(validate_model_output("billing billing")[2], "flagged_invalid_output")

    def test_latest_ledger_and_resume(self):
        def rows(name):
            return [json.loads(line) for line in (a.OUTPUTS / name).read_text().splitlines()]
        runs = rows("agent_runs.jsonl")
        resumed = json.loads((a.ROOT / "state/S1_checkpoint_demo.json").read_text())
        self.assertEqual([step["tool"] for step in resumed["steps"]],
                         ["get_order", "search_policy", "calculate_refund", "issue_refund"])
        actions = [(step["tool"], step["arguments"]["order_id"], step["arguments"]["refund_inr"])
                   for run in runs + [resumed] for step in run["steps"]
                   if step["tool"] in ("issue_refund", "escalate_to_human")]
        self.assertEqual(len(actions), 4)
        ledger = rows("refund_ledger.jsonl")
        self.assertEqual([(r["tool_name"], r["order_id"], r["refund_inr"]) for r in ledger[-4:]], actions)
        for run, amount in zip(runs, [128.25, 135, 1999, 0, 0, 0, 0], strict=True):
            self.assertAlmostEqual(run["refund_inr"], amount, delta=0.01)
