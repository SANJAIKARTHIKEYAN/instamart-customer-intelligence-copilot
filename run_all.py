"""Run all project entry points in isolated processes using the active Python."""

import csv
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from importlib import metadata
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parent
LEDGER = "outputs/refund_ledger.jsonl"


def files(directory, names):
    return tuple(f"{directory}/{name}" for name in names.split())


# Files belong to the step that actually produces them. Some steps only test.
STAGES = {
    "Generate data": {
        "generate_data.py": files("data/raw", "customers.csv products.csv orders.csv "
                                  "tickets.csv policy_eval.csv agent_scenarios.csv")
        + files("data/policies", "delivery_policy.txt escalation_policy.txt payment_policy.txt "
                                "privacy_policy.txt refund_policy.txt"),
    },
    "Part A": {
        "run_part_a.py": files("data/clean", "customers.csv products.csv orders.csv")
        + ("data/instamart.db", "outputs/raw_audit.json"),
        "src.part_a.validate_data": (),
        "src.part_a.analyze_sql": ("outputs/part_a_analysis.json",),
    },
    "Part B": {
        "src.part_b.rfm_analysis": ("outputs/part_b/rfm_analysis.csv",),
        "src.part_b.customer_segmentation": files("outputs/part_b", "kmeans_evaluation.csv customer_clusters.csv"),
        "src.part_b.pca_analysis": files("outputs/part_b", "customer_cluster_profiles.csv "
                                        "pca_coordinates.csv pca_explained_variance.csv"),
        "src.part_b.export_customer_segments": ("outputs/customer_segments.csv",),
        "src.part_b.lapse_prediction": files("outputs", "lapse_model.joblib retention_list.csv")
        + files("outputs/part_b", "lapse_metrics.json lapse_test_predictions.csv "
                                "lapse_feature_importance.csv lr_coefficients.csv rf_top_features.csv"),
        "src.part_b.retention_list": (),
    },
    "Part C": {
        "src.part_c.ticket_preprocessing": ("outputs/part_c/ticket_guardrail_audit.csv",),
        "src.part_c.pii_redaction": ("outputs/part_c/tickets_redacted.csv",),
        "src.part_c.ticket_classification": files("outputs/part_c", "zero_shot_results.csv "
            "zero_shot_retry_log.csv few_shot_results.csv few_shot_retry_log.csv"),
        "src.part_c.retry_validation": ("outputs/part_c/retry_log.csv", "outputs/triage_retry_log.txt"),
        "src.part_c.token_budget": files("outputs/part_c", "triage_budget_demo.csv budget_demo_retry_log.csv") + ("outputs/triage_budget_demo.csv",),
        "src.part_c.segment_routing": files("outputs/part_c", "triage_results.csv final_retry_log.csv") + ("outputs/triage_results.csv",),
    },
    "Part D": {
        "src.part_d.document_chunking": ("outputs/part_d/policy_chunks.csv",),
        "src.part_d.retrieval": (),
        "src.part_d.rag_evaluation": files("outputs/part_d", "policy_chunks_no_overlap.csv "
                                          "rag_evaluation_details.csv rag_evaluation_summary.csv"),
        "src.part_d.refund_tools": (),
        "src.part_d.react_agent": ("outputs/agent_runs.jsonl", "outputs/part_d/agent_runs.jsonl",
                                   "outputs/part_d/safe_stopping_demo.json", LEDGER)
        + tuple(f"state/S{i}-run.json" for i in range(1, 8))
        + ("state/TOKEN_LIMIT_DEMO-run.json", "state/MAX_ITERATIONS_DEMO-run.json"),
        "src.part_d.checkpoint_resume": ("state/S1_checkpoint_demo.json",
                                         "outputs/part_d/checkpoint_resume_result.json", LEDGER),
        "src.part_d.agent_comparison": ("outputs/part_d/agent_comparison.txt",),
    },
}


def preflight(log, env):
    if sys.version_info < (3, 11):
        raise RuntimeError("Use Python 3.11 or newer for the scientific dependencies.")
    sources = ["mock_llm.py", "src/part_a/pipeline.py", "src/part_c/routing.py", "src/part_d/checkpoints.py"]
    for steps in STAGES.values():
        for name in steps:
            sources.append(name if name.endswith(".py") else name.replace(".", "/") + ".py")
    for name in sources:
        source = (ROOT / name).read_bytes()
        if not source.strip():
            raise ValueError(f"Empty source file: {name}")
        compile(source, name, "exec")
    sql = (ROOT / "sql/queries.sql").read_text(encoding="utf-8")
    if len([q for q in sql.split(";") if q.strip()]) != 7:
        raise ValueError("Expected seven statements in sql/queries.sql")

    for pin in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not pin.strip() or pin.startswith("#"):
            continue
        package, expected = pin.strip().split("==")
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = "missing"
        print(f"{package}: {installed} (pinned {expected})", file=log)
        if installed != expected:
            print(f"  Version difference: {pin}, found {installed}", flush=True)
    # Check actual imports, including native libraries, before replacing any data.
    execute(["-c", "import sqlite3, pandas, numpy, scipy, sklearn, joblib, mock_llm"],
            log, env)


def execute(args, log, env):
    log.flush()
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, env=env,
                   stdout=log, stderr=subprocess.STDOUT, check=True)


def signature(path):
    if not path.is_file():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def verify(name, previous):
    path = ROOT / name
    current = signature(path)
    if not current or not current[1] or current == previous:
        raise RuntimeError(f"Missing, empty or unchanged output: {name}")
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            if not next(rows, None) or not next(rows, None):
                raise ValueError(f"Expected a header and data in {name}")
    elif path.suffix == ".json":
        json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix == ".jsonl":
        with path.open("rb") as stream:
            if name == LEDGER and previous:
                stream.seek(previous[1])
            records = [json.loads(line) for line in stream if line.strip()]
            if not records:
                raise ValueError(f"No new records in {name}")


def main():
    start = perf_counter()
    log_path = ROOT / "logs" / f"pipeline_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    log_path.parent.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="0", PYTHONOPTIMIZE="0",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results = dict.fromkeys(["Preflight", *STAGES], ("SKIPPED", 0.0))
    with log_path.open("w", encoding="utf-8") as log:
        def report(message):
            print(message, flush=True)
            print(message, file=log, flush=True)

        report(f"Log: {log_path.relative_to(ROOT)}")
        print(sys.executable, sys.version, file=log)
        for stage in results:
            started = perf_counter()
            report(f"\nStarting {stage}")
            step = stage
            try:
                if stage == "Preflight":
                    preflight(log, env)
                else:
                    for step, outputs in STAGES[stage].items():
                        report(f"  Running {step}")
                        before = {name: signature(ROOT / name) for name in outputs}
                        execute([step] if step.endswith(".py") else ["-m", step], log, env)
                        for name in outputs:
                            verify(name, before[name])
                            print(f"Verified {name}", file=log)
                status = "PASSED"
            except (Exception, KeyboardInterrupt) as error:
                status = "FAILED"
                traceback.print_exc(file=log)
                report(f"  {step} failed: {error}. See {log_path.relative_to(ROOT)}")
            elapsed = perf_counter() - started
            results[stage] = status, elapsed
            report(f"{stage} {status} in {elapsed:.2f}s")
            if status == "FAILED":
                break

        report("\nExecution summary")
        for stage, (status, elapsed) in results.items():
            report(f"{stage:<16} {status:<8} {elapsed:8.2f}s")
        report(f"Total time: {perf_counter() - start:.2f}s")
    return int(any(status == "FAILED" for status, _ in results.values()))


if __name__ == "__main__":
    sys.exit(main())
