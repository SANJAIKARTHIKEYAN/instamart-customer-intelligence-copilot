# Instamart Customer Intelligence & Support Copilot

An end-to-end customer intelligence and AI-assisted support automation project built using Python, SQL, Machine Learning, NLP, Retrieval-Augmented Generation (RAG), and tool-calling agents.

## 1. Overview

The Instamart Customer Intelligence & Support Copilot demonstrates how customer data analytics, machine learning, and AI-assisted automation can improve customer understanding and support operations.

The project uses synthetic customer, product, order, support-ticket, and policy datasets. It is organized into four parts.

### Project Objectives

- Build a reliable analytical database from raw datasets.
- Analyze customer purchasing behaviour using RFM analysis.
- Segment customers using K-Means clustering.
- Predict customer lapse risk using machine learning.
- Classify support tickets with privacy and safety guardrails.
- Retrieve relevant policy information using RAG.
- Automate refund-support workflows using a ReAct agent.
- Implement validation, retry handling, token budgeting, human escalation, safe stopping, and checkpoint recovery.

### Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Database | SQLite |
| Query language | SQL |
| Machine Learning | Scikit-learn |
| Models | Logistic Regression, Random Forest, K-Means |
| Model evaluation | GridSearchCV, classification metrics |
| Text processing | Python Regex |
| Retrieval | TF-IDF, Cosine Similarity |
| AI simulation | Supplied mock_llm.py |
| Agent architecture | ReAct, tool calling |
| Model persistence | Joblib |

## 2. Reproduce

From the project root on Windows with Python 3.13, run these PowerShell commands in order.

1. Create a virtual environment with `py -3.13 -m venv .venv`.
2. Activate it with `.\.venv\Scripts\Activate.ps1`.
3. Install the pinned scientific stack with `python -m pip install -r requirements.txt`.
4. Run `python run_all.py` once. It runs the supplied generator before Part A.
5. Verify the resulting artifacts with `python -m unittest discover -s tests -v`.

On Linux or macOS use `python3.13 -m venv .venv` and `source .venv/bin/activate` for steps 1 and 2.

The runner uses the active Python interpreter. It checks the scripts, SQL and
package imports, then regenerates the synthetic CSVs and policies and runs
Parts A, B, C and D in order. No separate data preparation or API key is needed.
The existing random seeds are preserved. The model searches use one worker.

Each run replaces generated datasets, the SQLite database, trained model,
reports and demo checkpoint. The simulated refund ledger is append-only, so
repeated runs add new entries. Save any manual changes to generated files first.

The console shows progress and a timed summary of passed, failed and skipped
stages. See `logs/pipeline_*.log` for package versions, script output, file
checks and tracebacks. Differences from the pinned versions produce warnings
when the required libraries still import. For reproducible comparisons use the
pinned environment.

A failed check, script error or missing, empty or stale output stops the run
with a nonzero exit code. Files from skipped stages may still exist from an
earlier run. Correct the first failure in the log and rerun the same command.

After a full run, use `python -m unittest discover -s tests -v` to verify the saved results, fold boundaries and soft token limit.

The assessed workflow produces tabular PCA results and needs no plotting package.

## 3. Part A – Data Foundation and SQL Analytics

### Objective

Establish a reliable data foundation through raw-data auditing, data cleaning, SQLite database creation, SQL analysis, and Pandas cross-validation.

### Dataset Overview

| Dataset | Records |
|---|---:|
| Customers | 1,200 |
| Products | 40 |
| Orders | 13,084 |
| Support tickets | 164 |

### Raw audit

| Table | Shape | Raw findings |
|---|---|---|
| Customers | 1200 x 5 | 61 blank ages, 6 outside 10-100, 24 city spellings, 10 nonblank gender spellings, 30 blank genders |
| Products | 40 x 4 | No missing values |
| Orders | 13084 x 9 | 119 exact duplicates, 656 pending, 12309 distinct IDs, 120 nonnumeric amounts including 53 missing, 106 negative and 2541 blank delivery times |

| Table | Column | pandas dtype | Missing | Missing percent |
|---|---|---|---:|---:|
| customers | customer_id | object | 0 | 0.00% |
| customers | city | object | 0 | 0.00% |
| customers | signup_date | object | 0 | 0.00% |
| customers | age | float64 | 61 | 5.08% |
| customers | gender | object | 30 | 2.50% |
| products | product_id | object | 0 | 0.00% |
| products | product_name | object | 0 | 0.00% |
| products | category | object | 0 | 0.00% |
| products | price_inr | int64 | 0 | 0.00% |
| orders | order_id | object | 0 | 0.00% |
| orders | customer_id | object | 0 | 0.00% |
| orders | product_id | object | 0 | 0.00% |
| orders | quantity | int64 | 0 | 0.00% |
| orders | order_ts | object | 0 | 0.00% |
| orders | status | object | 0 | 0.00% |
| orders | discount_pct | int64 | 0 | 0.00% |
| orders | order_amount | object | 53 | 0.41% |
| orders | delivery_minutes | float64 | 2541 | 19.42% |

### Cleaning in execution order

1. Trim city names and apply title case. This changed 476 values, leaving Pune 227, Delhi 210, Bengaluru 197, Chennai 191, Hyderabad 191 and Mumbai 184.
2. Strip and lowercase gender, mapping m/male to male, f/female to female and blanks to unknown. This changed 950 values including 30 blanks. Final counts were 610 female, 560 male and 30 unknown.
3. Replace the six ages outside 10-100 with missing values. Fill all 67 missing ages using the city median via groupby and transform, retaining fractional medians. The result spans 18-60 with no missing ages. Parse all 1200 signup dates as datetimes.
4. Parse all 13084 order timestamps. Remove 119 identical rows, then sort by timestamp within each order ID and keep the latest. This removes 656 earlier pending records and leaves zero pending orders.
5. Convert amounts to numeric, coercing invalid values to missing. Repair all 112 missing amounts remaining after deduplication using `round(price_inr * quantity * (1 - discount_pct / 100), 2)`. No amounts remain missing.
6. Replace 105 remaining negative delivery durations with missing values. Within completed orders, fill 774 gaps with exact category medians using groupby and transform. No completed duration is missing. Leave all 1199 cancelled durations missing because no delivery took place.
7. Preserve the 40 products unchanged. Export each clean table as CSV and to SQLite, where order timestamps use `YYYY-MM-DD HH:MM:SS`. Run `python -m src.part_a.validate_data` to print `ALL CHECKPOINTS PASSED` after the assertions succeed.

### Cleaned Order Results

| Measure | Result |
|---|---:|
| Final orders | 12,309 |
| Completed orders | 11,110 |
| Cancelled orders | 1,199 |
| Completed-order revenue | INR 2,998,668.80 |

### SQLite Database

The cleaned datasets are stored in `data/instamart.db`.

Tables:

- customers
- products
- orders

### SQL Analysis

The runner executes all seven statements in `sql/queries.sql` through pandas against SQLite.

| Query | Completed-order result |
|---|---|
| Q1 | Orders above INR 500 and qualifying spend above INR 8000 yield 30 customers |
| Q2 | 30 city/category cells total INR 2998668.80. Bengaluru Electronics leads at INR 233909.45 |
| Q3 | 11 products are priced above the catalogue mean |
| Q4 | 25 customers have no completed orders |
| Q5 | 550 customers exceed mean spend of INR 2552.06 |
| Q6 | 1175 ranked customers across six cities. Eight rows differ between RANK and ROW_NUMBER |
| Q7 | 183 daily rows. Last cumulative revenue is INR 2998668.80 |

RANK shares a position across equal spends and leaves gaps, DENSE_RANK shares positions without gaps, and ROW_NUMBER gives tied customers distinct positions using ID order.

The pandas city-by-category pivot with margins sums to INR 2998668.80, matching Q2. Named aggregation and the Q6 window query give the following results.

| City | Sum INR | Mean INR | Count | Leading customer | Spend INR |
|---|---:|---:|---:|---|---:|
| Bengaluru | 523643.40 | 276.47 | 1894 | C0082 | 12856.20 |
| Chennai | 463629.15 | 272.72 | 1700 | C0930 | 10151.40 |
| Delhi | 502829.80 | 243.62 | 2064 | C0291 | 13742.60 |
| Hyderabad | 528589.90 | 284.95 | 1855 | C0743 | 12730.05 |
| Mumbai | 479058.50 | 297.00 | 1613 | C0693 | 14766.55 |
| Pune | 500918.05 | 252.48 | 1984 | C0426 | 10377.10 |

### EDA findings

1. **Where is revenue highest?** Hyderabad leads at INR 528,589.90. Delhi has the most orders (2,064), while Mumbai has the highest mean basket (INR 297). The pivot and SQL totals agree.
2. **What is a typical order?** A long right tail (skew 4.61) pulls the mean to INR 269.91. The median of INR 135 better represents a typical purchase.
3. **How many orders are unusual?** Q1 and Q3 are INR 64.80 and 297.00. The IQR of 232.20 gives fences of -283.50 and 645.30. No orders fall below and 897 exceed the upper fence. Large baskets warrant review before exclusion.
4. **Which variables move together?** Among amount, discount percentage, quantity and delivery minutes, amount and discount have the strongest absolute Pearson correlation (r ≈ -0.095). The association is weak and cannot establish causation. Amount and quantity correlate at +0.087.

### Part A Outputs

- `data/clean/customers.csv`
- `data/clean/products.csv`
- `data/clean/orders.csv`
- `data/instamart.db`
- `outputs/raw_audit.json`
- `outputs/part_a_analysis.json`
- `sql/queries.sql`

## 4. Part B – Customer Segmentation and Lapse Prediction

### Objective

Understand customer purchasing behaviour, identify customer segments, and predict customer lapse risk using machine learning.

### RFM Analysis

RFM represents:

- Recency: Time since the last completed purchase.
- Frequency: Number of completed purchases.
- Monetary: Total completed-order spending.

For 1,175 customers, recency uses whole days between 2025-10-01 00:00:00 and the last completed timestamp. Its median is 19 days and range is 0-180. Distinct completed order frequency averages 9.46 and peaks at 33. Total completed spend averages INR 2552.06 and peaks at INR 14766.55.

### K-Means Customer Segmentation

StandardScaler transforms all three RFM columns before K-Means with n_init=10 and random_state=42.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 1820.76 | 0.465 |
| 3 | 1268.23 | 0.445 |
| 4 | 743.07 | 0.526 |
| 5 | 617.37 | 0.480 |
| 6 | 503.17 | 0.482 |
| 7 | 408.46 | 0.416 |
| 8 | 366.50 | 0.412 |

Eight centroids can sit closer to individual customer profiles than two, reducing squared distances and inertia. Inertia alone rewards finer splits even when clusters overlap, as the lower silhouette at K=8 shows.

Four clusters give the highest silhouette. The inertia reduction falls from 525.16 at K=4 to 125.70 at K=5. Four groups separate high spend, high frequency, occasional shopping and long inactivity into distinct campaign decisions.

| ID | Segment | Size | Mean R days | Mean F | Mean M INR | Recommended action |
|---|---|---:|---:|---:|---:|---|
| 0 | Occasional Customers | 436 | 28.86 | 3.77 | 1057.62 | Test a reminder for a second basket |
| 1 | High-Value Premium Customers | 138 | 24.12 | 6.77 | 7129.70 | Offer priority support for high-value orders |
| 2 | Loyal Frequent Customers | 419 | 8.77 | 19.40 | 3410.02 | Offer repeat-order bundles |
| 3 | At-Risk Dormant Customers | 182 | 109.04 | 2.20 | 685.99 | Test a win-back offer against a control group |

Only cluster 1 has the highest mean monetary value and receives `is_premium=True`.
Two-component PCA on scaled RFM explains 63.43% and 21.80% (85.23% combined).

Cluster IDs are arbitrary. Identify Premium by mean spend when comparing runs.

### Lapse Prediction

Eligibility requires a completed order before 2025-09-01. A customer is lapsed (positive class 1)
if they have no completed order from September 1 through September 30. The lapse rate is 38.32%.
The stratified 80/20 split uses random_state=42.

The cohort contains

| Measure | Result |
|---|---:|
| Customers | 1,156 |
| Lapsed customers | 443 |
| Retained customers | 713 |
| Training records | 924 |
| Testing records | 232 |

### Model evaluation

The feature table uses recency, completed-order frequency and spend, mean completed-order
discount and delivery time, cancellations divided by final-status orders, age, tenure in days,
city, gender and most frequent completed category (alphabetical tie break). No orders dated
2025-09-01 or later enter the feature aggregation. No Task 3 segment labels are features.
No encoder, scaler or resampler sees test rows during fitting. StandardScaler learns the
training frequency mean 8.114719 versus 8.028547 for the full cohort. The stratified split balances lapse labels, so the mix of order frequencies can still differ. All 11 predictors have zero missing values. Nominal features
use OneHotEncoder with drop='first'.

GridSearchCV uses cv=5 and scoring='f1'. LogisticRegression(max_iter=1000) searches
C in [0.01, 0.1, 1, 10, 100] for 25 fits. RandomForestClassifier(n_estimators=100,
random_state=42) searches max_depth in [3, 5, 8] and min_samples_leaf in [5, 10, 20]
for 45 fits. The always-retained baseline has accuracy 61.64%, zero precision, recall and
F1 with zero_division=0. The LR matrix is [[111, 32], [31, 58]]. RF identifies the
same 58 lapses with two fewer false positives and exceeds the 0.55 F1 floor.

The restored two-model workflow uses Part A's cleaned CSVs. Customer features
aggregate orders before September 2025. Segment labels are excluded. Model
preprocessing is fitted inside each of five stratified training folds using
GridSearchCV and lapsed-class F1. Each best candidate is refitted on all 924 training rows.

| Candidate | Best setting | CV F1 | Test precision | Test recall | Test F1 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | C = 100 | 0.6506 | 0.6444 | 0.6517 | 0.6480 |
| Random Forest | Depth 8, minimum leaf 10 | 0.6811 | 0.6591 | 0.6517 | 0.6554 |
| Separate oversampled logistic experiment | C = 100 | No retuning | 0.5891 | 0.8539 | 0.6972 |

After tuning both candidates, I selected Random Forest for its higher test F1 (0.6554 versus 0.6480), above the 0.55 minimum. Both miss 31 lapses, each a lost chance to retain a customer. The forest targets two fewer loyal customers unnecessarily, saving incentives and reducing unwanted messages. Its accuracy was 0.7371 and ROC-AUC was 0.7808, with confusion matrix `[[113, 30], [31, 58]]` (retained first).

The separate oversampling experiment reached 570 training rows per class and caught 18 more lapses than original Logistic Regression with 21 more false alarms.

The existing test set was previously examined and is used for selection.
Part A medians include information from the full dataset. These scores are
descriptive. The earlier training-only comparison is archived separately.
Recall changed most after training-only oversampling (+0.2022). Retaining all 924
original training rows and sampling 216 extra lapsed rows with replacement at seed 42
reduces missed lapses, but more retained customers would receive unnecessary outreach.

| RF feature | Importance | Interpretation |
|---|---:|---|
| Frequency | 0.2796 | Repeat activity contributes most to the splits |
| Monetary | 0.2712 | Aggregate spend separates purchasing patterns |
| Recency | 0.1151 | Time since purchase helps identify inactivity |
| Average delivery minutes | 0.0613 | Delivery history contributes less than purchasing behaviour |
| Cancellation rate | 0.0523 | Failed purchases add a smaller signal |

The strongest absolute LR coefficients are negative. Higher frequency (-1.6982)
is associated with lower lapse odds. A preference for Electronics (-1.1367)
or Grocery (-0.4487) indicates lower fitted odds than the omitted Dairy category
with other features held constant. These associations do not imply causal effects.

### Model Persistence

The selected model was saved using Joblib, reloaded, and checked against its original predictions.

The top 10 included one lapse among 40 Premium test customers with 12 lapses.
The ranking is illustrative and is not leakage-free because Premium status incorporates September purchases. The export columns are `customer_id,lapse_probability,actually_lapsed`.

### Part B Outputs

- `outputs/customer_segments.csv`
- `outputs/lapse_model.joblib`
- `outputs/retention_list.csv`
- `outputs/part_b/`

Additional outputs include cluster profiles, K-Means evaluation, PCA coordinates, lapse metrics, test predictions, feature importance, and model coefficients.

## 5. Part C – Support Ticket Triage with Guardrails

### Objective

Build a support-ticket classification and routing workflow with privacy protection, validation, retry handling, token-budget enforcement, and customer-segment-aware routing.

The implementation uses the supplied simulated language model.

### Ticket Preprocessing

The supplied dataset contains 164 tickets.

| Status | Tickets |
|---|---:|
| Eligible | 156 |
| Skipped empty | 4 |
| Flagged long | 4 |
| Total | 164 |

The maximum configured input length is 400 estimated tokens.

### PII Redaction

The system detects and redacts:

- Email addresses.
- Phone numbers.
- Order IDs.

The recorded run applied 278 redactions:

| PII type | Redactions |
|---|---:|
| Email | 55 |
| Phone | 91 |
| Order ID | 132 |
| Total | 278 |

Redaction runs in the order shown above. The patterns are `[\w.+-]+@[\w-]+\.[\w.]+`,
`\b[6-9]\d{9}\b` and `ORD-\d{6}`, replaced by `[EMAIL]`, `[PHONE]` and `[ORDER_ID]`.
Reapplying the patterns found zero matches in the redacted texts. Only the redacted text
is sent as the user message. The retry wrapper blocks any remaining match before dispatch.
The four long inputs each measured 734 estimated tokens.

### Ticket Classification

Supported categories:

- Billing
- Delivery
- Technical
- Fraud

Both zero-shot and few-shot classification were implemented.

The output validation process checks structured JSON responses, applies controlled keyword fallback where permitted, and flags invalid outputs for human review.

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Classified tickets | 147 | 147 |
| Accuracy | 85.71% | 100.00% |
| Total tokens | 21,256 | 37,324 |
| Tokens per classified ticket | 144.60 | 253.90 |
| Correct classifications | 126 | 147 |

Each full run classified 135 tickets from valid JSON and 12 from exactly one allowed
keyword in non-JSON output. Nine invalid outputs, four blanks and four overlength
tickets went to humans. Only the 147 rule-validated results were scored.
The zero-shot confusion table uses actual categories as rows.

| Actual / predicted | Billing | Delivery | Fraud | Technical |
|---|---:|---:|---:|---:|
| Billing | 38 | 0 | 0 | 0 |
| Delivery | 0 | 36 | 0 | 0 |
| Fraud | 11 | 0 | 23 | 0 |
| Technical | 10 | 0 | 0 | 29 |

Few-shot cost 16,068 additional tokens across 156 requests (103 each). It corrected 21 errors, including 11 fraud tickets previously sent to billing. I chose it because better fraud routing justified the added cost within the 100,000-token budget (37,324 used). The mock changes keyword priority when it sees examples, so live accuracy remains unknown.

### Retry Handling and Token Budget

Transient failures are handled using exponential backoff and jitter, with a maximum of three retries.

All 19 transient failures recovered on retry zero. The retry delay for retry n is
`0.05 * 2**n * random.uniform(0.9, 1.15)` seconds. Each logged delay was within
0.045 to 0.0575 seconds. Each batch resets the supplied mock and preserves file order.

The 6,000-token zero-shot demo uses a soft stop. It marked 112 tickets
`budget_exhausted` and routed them to human review. The last call took usage from 5,878 to 6,010. No further eligible requests were sent.

The segment-aware routing workflow used a 100,000-token budget.

### Segment-Aware Routing

| Condition | Destination | Priority |
|---|---|---|
| Fraud | Security team | HIGH |
| Premium customer | Premium desk | HIGH |
| Invalid output | Human review | NORMAL |
| Empty or long ticket | Human review | NORMAL |
| Budget exhausted | Human review | NORMAL |
| Other valid tickets | Support queue | NORMAL |

Human review takes precedence over fraud, then the Part B is_premium flag,
then standard support. Missing customers default to non-Premium.

Recorded routing distribution

| Destination | Tickets |
|---|---:|
| Support queue | 102 |
| Security team | 34 |
| Human review | 17 |
| Premium desk | 11 |
| Total | 164 |

### Part C Outputs

- `outputs/part_c/tickets_redacted.csv`
- `outputs/part_c/ticket_guardrail_audit.csv`
- `outputs/part_c/zero_shot_results.csv`
- `outputs/part_c/few_shot_results.csv`
- `outputs/triage_budget_demo.csv` (routed demo)
- `outputs/triage_retry_log.txt` (ticket ID, retry number, wait in seconds)
- `outputs/part_c/triage_budget_demo.csv` (diagnostic detail)
- `outputs/triage_results.csv`
- Retry logs and additional evaluation outputs under `outputs/part_c/`.

## 6. Part D – Policy RAG Assistant and Refund Agent

### Objective

Implement a policy-grounded RAG assistant and a simulated refund-support agent using document retrieval, tool calling, ReAct orchestration, safety controls, and checkpoint recovery.

### Policy Document Chunking

Five policy documents are stored under `data/policies/`.

The chunking implementation uses:

- 40-word chunks.
- 10-word overlap.
- TF-IDF vectorization.
- Cosine similarity.
- Top-3 retrieval.

Chunks start at word zero and advance by 30 until the first chunk reaches the end.
Refund, delivery, escalation, payment and privacy contribute 4, 3, 3, 3 and 2 chunks
respectively. TF-IDF assigns weight to terms frequent in one chunk and rare across
the corpus. Cosine similarity compares the direction of the query and chunk vectors
to rank their vocabulary overlap. A paraphrase such as "reimbursement" for "refund"
can fail to match because the vectorizer does not infer synonyms.

### RAG Evaluation

The evaluation contains 14 questions:

- 12 answerable questions.
- 2 unsupported questions.

| Metric | With overlap | Without overlap |
|---|---:|---:|
| Document accuracy | 100% | 100% |
| Fact accuracy | 100% | 83.33% |
| Fallback accuracy | 100% | 100% |

With overlap the expected document appeared in the top three for 12/12, the
answer contained the exact expected fact for 12/12, and 2/2 unsupported requests
began with "I could not find". With zero overlap, the 13 chunks gave 12/12, 10/12
and 2/2. The late-delivery question lost "more than 45 minutes" and the failed
payment question lost "48 hours". The subject and the fact fell on opposite sides
of a chunk boundary, so the mock selected a sentence fragment without the answer.

### Refund Tools

Five tools are implemented:

1. `get_order`
2. `search_policy`
3. `calculate_refund`
4. `issue_refund`
5. `escalate_to_human`

### Refund Rules

- Only completed orders qualify for refunds.
- Delivery exceeding 45 minutes qualifies for a full order-amount refund.
- Delivery within 45 minutes does not qualify for a late-delivery refund.
- Refunds up to and including INR 1,000 may be issued automatically.
- Refunds above INR 1,000 require human approval.

Requests are assumed to fall within the seven-day policy window. All refund operations are simulated. No real payment transactions take place.

### ReAct Agent Scenarios

| ID | Status | Refund or escalation INR | Calls | Tokens |
|---|---|---:|---:|---:|
| S1 | REFUND | 128.25 | 5 | 1405 |
| S2 | REFUND | 135.00 | 5 | 1405 |
| S3 | ESCALATE | 1999.00 | 5 | 1403 |
| S4 | DENIED | 0.00 | 4 | 1003 |
| S5 | DENIED | 0.00 | 3 | 628 |
| S6 | NOT_FOUND | 0.00 | 2 | 266 |
| S7 | FALLBACK_MAX_ITERATIONS | 0.00 | 6 | 3582 |

### Safe Stopping

S7 used six calls under the default 6000-token limit. With a 200-token limit S1
returned `FALLBACK_TOKEN_LIMIT` after 2 calls and 296 tokens. Only get_order ran.
With a zero-second limit S1 returned `FALLBACK_TIMEOUT` before any model or tool call.
Fallback messages summarize the request and prior actions for human support.

### Checkpoint and Resume

The checkpoint demonstration interrupts scenario S1 after two completed tools and resumes execution without repeating those completed tool executions.

Recorded tool sequence:

```text
get_order
search_policy
calculate_refund
issue_refund
```

Recorded result:

```text
REFUND: INR 128.25 issued.
```

The demonstration recorded five model calls and four tool executions.

### ReAct and plan-and-execute

ReAct made 30 calls and used 9692 tokens in seven scenarios. S1 needed five calls
and 1405 tokens because each call included the accumulated observations. S5 needed
three calls and 628 tokens, while S6 stopped after two calls and 266 tokens.
A planner that requests the entire tool sequence once and replans only on error
could avoid repeatedly sending policy passages. It would need a conditional stop
or a fresh plan when S6 returns NOT_FOUND or S5 reports cancellation. I prefer ReAct
here because those observations determine whether issuing money is permissible.
The planner comparison is conceptual. Only ReAct was measured.

### Part D Outputs

- `outputs/part_d/policy_chunks.csv`
- `outputs/part_d/policy_chunks_no_overlap.csv`
- `outputs/part_d/rag_evaluation_details.csv`
- `outputs/part_d/rag_evaluation_summary.csv`
- `outputs/agent_runs.jsonl` (seven benchmark runs)
- `state/<run_id>.json` (updated after each tool observation)
- `outputs/part_d/safe_stopping_demo.json`
- `outputs/part_d/checkpoint_resume_result.json`
- `outputs/part_d/agent_comparison.txt`
- `outputs/refund_ledger.jsonl`
- `state/S1_checkpoint_demo.json`

## 7. Limitations and Next Steps

### Limitations

1. The datasets are synthetic and do not represent actual Instamart customer or operational data.
2. The language model is simulated using the supplied `mock_llm.py`; the project does not depend on a hosted LLM API.
3. RAG retrieval uses TF-IDF and cosine similarity rather than a production vector database.
4. The RAG evaluation uses a limited benchmark of 14 questions.
5. Refund processing is simulated and does not transfer actual money.
6. Machine-learning evaluation results are specific to the supplied synthetic dataset and are not production performance guarantees.
7. Premium is a post-hoc whole-window label that includes September activity. The retention list is illustrative and is not leakage-free.
8. The agent comparison report does not constitute a separate measured Plan-and-Execute benchmark.

### Next Steps

- Evaluate the models on larger and real-world datasets.
- Integrate a production language model through a secure API.
- Explore vector databases and semantic embedding-based retrieval.
- Expand the policy evaluation benchmark.
- Integrate authenticated support systems and real order-management APIs.
- Add monitoring, logging, and deployment infrastructure.
- Conduct further security, privacy, and performance testing.
