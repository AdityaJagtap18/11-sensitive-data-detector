# POC 11 — Sensitive Data Detector (Microsoft Presidio)

A local Python application for detecting, analyzing, evaluating, and redacting personally identifiable information (PII) in customer support messages before text is forwarded to downstream analytics systems or AI workflows.

---

## Business Problem

Customer support tickets, chat transcripts, and email escalations routinely contain sensitive personal data—customer names, phone numbers, email addresses, residential cities, and internal account identifiers. Sending raw support text directly to BI warehouses, third-party analytics tools, or AI pipelines introduces privacy exposure, regulatory risk, and accidental leakage of customer records.

Organizations need a repeatable, inspectable preprocessing layer that:
- Detects structured and unstructured PII locally without calling external APIs or LLMs.
- Redacts or masks sensitive spans while keeping operational context intact.
- Surfaces detection confidence and failure modes (false positives and false negatives) against annotated ground truth.

---

## What the Application Does

1. **Single Text Detection & Redaction:** Inspects individual messages locally, highlights detected spans side-by-side against redacted output, and reports confidence scores and character offsets.
2. **Batch CSV Processing:** Processes uploaded CSV files across any chosen text column, preserves `record_id`, reports empty/invalid rows without halting the batch, and exports sanitized CSVs strictly separated from raw input text.
3. **Configurable Anonymization:** Supports Presidio-backed `replace` (`[PERSON]`), `mask` (full or partial `*` masking), and `redact` (`[REDACTED]`), with per-category selection.
4. **Detection Analysis:** Visualizes entity distributions, confidence score distributions, top PII-heavy records, and concrete false-positive / false-negative examples using Plotly.
5. **Ground-Truth Evaluation:** Benchmarks Presidio detections against a 120-record synthetic dataset (`302` annotated spans) using exact span matching and a secondary overlap-based diagnostic.

---

## Architecture

```text
11-sensitive-data-detector/
├── app.py                      # Streamlit multi-page application
├── config.py                   # Entities, thresholds, spaCy config, custom recognizer patterns
├── requirements.txt            # Core dependencies
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml             # Clean light-mode UI theme
├── services/
│   ├── __init__.py
│   ├── recognizers.py          # Custom IndianPhoneRecognizer & AccountIdRecognizer
│   ├── analyzer.py             # PIIDetectionService (Presidio AnalyzerEngine + spaCy NER)
│   ├── anonymizer.py           # PIIAnonymizationService (Presidio AnonymizerEngine)
│   ├── batch_processor.py      # Resilient CSV batch pipeline with row-level error isolation
│   └── evaluation.py           # Exact-span & overlap-diagnostic evaluator
├── data/
│   ├── generate_dataset.py     # Synthetic ticket & ground-truth generator (120 records)
│   ├── synthetic_tickets.csv   # Generated synthetic support dataset
│   └── ground_truth.json       # Character-offset validated ground-truth annotations
├── utils/
│   ├── __init__.py
│   ├── text_utils.py           # HTML span highlighting & safe exception summaries
│   └── export_utils.py         # Sanitized CSV export helpers (excludes raw input column)
├── tests/
│   ├── conftest.py
│   ├── test_recognizers.py
│   ├── test_analyzer.py
│   ├── test_anonymizer.py
│   ├── test_batch_processor.py
│   └── test_evaluation.py
└── outputs/
    └── .gitkeep
```

---

## Technology Stack

- **Python:** 3.12
- **Detection Engine:** Microsoft Presidio Analyzer (`presidio-analyzer`)
- **Anonymization Engine:** Microsoft Presidio Anonymizer (`presidio-anonymizer`)
- **NLP Engine:** spaCy (`spacy`) with `en_core_web_lg`
- **Data Processing:** `pandas`
- **UI & Visualization:** `streamlit`, `plotly`
- **Testing:** `pytest`

All detection and anonymization runs locally in-process; no input text is transmitted to external APIs or cloud LLMs.

---

## Installation Instructions (Linux)

```bash
cd ~/Desktop/11-sensitive-data-detector
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

*(On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.)*

---

## How to Generate Synthetic Data

The synthetic dataset (`120` non-real support tickets covering formal tickets, informal chats, multi-occurrence messages, single-entity messages, zero-PII messages, and ambiguous/difficult edge cases) is generated and offset-validated via:

```bash
source .venv/bin/activate
python -m data.generate_dataset
```

This writes:
- `data/synthetic_tickets.csv`
- `data/ground_truth.json` (each annotation includes `entity_type`, `start`, `end`, and `expected_value`, asserted against `text[start:end]`)

---

## How to Run the Application & Tests (Linux)

### Run the Test Suite

```bash
source .venv/bin/activate
pytest -v
```

### Launch the Streamlit Application

```bash
source .venv/bin/activate
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Supported PII Categories

| Entity | Example | Primary Detection Mechanism |
| --- | --- | --- |
| `PERSON` | `Rahul Sharma` | Presidio `SpacyRecognizer` (spaCy NER `PERSON`) |
| `EMAIL_ADDRESS` | `rahul@example.com` | Presidio built-in `EmailRecognizer` |
| `PHONE_NUMBER` | `+91 9876543210` | Presidio `PhoneRecognizer` (`IN`, `US`, `GB`) + custom `IndianPhoneRecognizer` |
| `LOCATION` | `Pune`, `Maharashtra` | Presidio `SpacyRecognizer` (spaCy NER `GPE` / `LOC`) |
| `ACCOUNT_ID` | `ACC-2026-001` | Custom `AccountIdRecognizer` |

---

## How Custom Recognizers Work

Implemented in `services/recognizers.py` and configured in `config.py`:

1. **`IndianPhoneRecognizer` (`PHONE_NUMBER`):**
   - **Country-prefixed mobile (`0.85`):** `(?<!\w)(?:\+91|0091|91)[\s\-]?[6-9]\d{4}[\s\-]?\d{5}(?!\w)` — matches `+91 9876543210`, `+91-98450-11223`, `91 9829012345`.
   - **Trunk-prefixed mobile (`0.75`):** `(?<!\w)0[6-9]\d{4}[\s\-]?\d{5}(?!\w)` — matches `09823012345`.
   - **STD landline (`0.70`):** `(?<!\w)(?:\+91[\s\-]?|0)(?:11|20|22|33|40|44|79|80)[\s\-]\d{7,8}(?!\w)` — matches `020-25678901`, `022-26543210`.
   - **Bare 10-digit mobile (`0.35` base score + context boost):** `(?<!\d)[6-9]\d{4}[\s\-]?\d{5}(?!\d)` — intentionally scored below the default `0.40` threshold unless phone-specific context words (`phone`, `mobile`, `call`, `whatsapp`, `contact`, `helpline`, etc.) appear nearby. Generic words like `"number"` are excluded to avoid flagging tracking/order IDs.

2. **`AccountIdRecognizer` (`ACCOUNT_ID`):**
   - **Structured ID (`0.85`):** `\b(?:ACC|ACCT|CUST|CID|UID|MEM|SUB|CLI)[-_](?:\d{4}[-_]\d{3,6}|\d{4,10})\b` — matches `ACC-2026-001`, `CUST-102938`, `ACCT-449201`.
   - **Alphanumeric prefixed ID (`0.75`):** `\b(?:ACC|ACCT|CUST)[-_][A-Z0-9]{2,4}[-_]\d{3,6}\b`.
   - Plain numeric strings (`44512`, `411001`, `456789123456`) and non-account prefixes (`ORD-99812`, `INV-2026-091`, `TKT-2026-441`) are deliberately excluded.

---

## Redaction Methods

Implemented in `services/anonymizer.py` using Presidio's `AnonymizerEngine` and `OperatorConfig`:

- **`replace`:** Replaces detected spans with entity type labels (`[PERSON]`, `[EMAIL_ADDRESS]`, `[PHONE_NUMBER]`, `[LOCATION]`, `[ACCOUNT_ID]`).
- **`mask`:** Replaces characters with `*` (full masking by default; optional partial masking for `PHONE_NUMBER` and `ACCOUNT_ID` that masks leading characters while keeping at most a small trailing suffix on longer tokens).
- **`redact`:** Replaces selected detected spans with `[REDACTED]`.

Users can detect all categories while choosing a subset of entity types to anonymize. Original messages are kept separate in memory and never overwritten or included in sanitized CSV exports.

---

## Evaluation Methodology

`services/evaluation.py` compares Presidio output against `data/ground_truth.json` (`120` records, `302` ground-truth spans):

- **Primary Criterion (Exact Span Match):** A prediction counts as a True Positive only if `(entity_type, start, end)` matches the ground truth exactly. Any span mismatch (e.g., predicting `"Malhotra"` instead of `"Pooja Malhotra"`, or `"Goa airport"` instead of `"Goa"`) counts as both a False Positive and a False Negative.
- **Secondary Diagnostic (Overlap-Based Match):** Greedy 1-to-1 matching of same-type predictions with overlapping character spans (`min(p.end, t.end) > max(p.start, t.start)`), clearly separated from the primary exact-span metrics.

---

## Actual Evaluation Results (Synthetic Dataset, Threshold = `0.40`)

Measured with `PIIDetectionService` (`en_core_web_lg`, `threshold = 0.40`) across `120` synthetic records (`302` ground-truth entities):

### Primary Exact-Span Metrics

| Category | Support | TP | FP | FN | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PERSON` | 67 | 53 | 14 | 14 | 0.7910 | 0.7910 | 0.7910 |
| `EMAIL_ADDRESS` | 52 | 52 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PHONE_NUMBER` | 56 | 54 | 3 | 2 | 0.9474 | 0.9643 | 0.9558 |
| `LOCATION` | 63 | 53 | 4 | 10 | 0.9298 | 0.8413 | 0.8833 |
| `ACCOUNT_ID` | 64 | 63 | 0 | 1 | 1.0000 | 0.9844 | 0.9921 |
| **OVERALL (Exact)** | **302** | **275** | **21** | **27** | **0.9291** | **0.9106** | **0.9197** |

### Secondary Overlap-Based Diagnostic

- **OVERALL (Overlap):** `TP = 283`, `FP = 13`, `FN = 19` → **Precision = `0.9561`**, **Recall = `0.9371`**, **F1 = `0.9465`**.
- Notably, `PERSON` improves from `0.7910` (exact) to `0.8955` (overlap), showing that several `PERSON` errors are partial-span boundary mismatches rather than complete misses.

*Note: These results are specific to the 120-record synthetic dataset and do not guarantee equivalent performance on real-world customer messages.*

---

## Limitations, Failure Cases & Security Disclaimer

### Known Failure Cases Observed
- **Lowercase informal text:** Uncapitalized names and cities (e.g., `"rahul"`, `"pune"`, `"aditi sharma"`, `"nashik"`) are frequently missed by `en_core_web_lg` NER.
- **Partial span boundaries & entity type confusion:** spaCy occasionally detects only a surname (`"Malhotra"` instead of `"Pooja Malhotra"`), expands locations (`"Goa airport"` vs `"Goa"`), or mistags capitalized UI/header words (`"Billing Desk"`, `"Email"`, `"Visakhapatnam"`) as `PERSON`.
- **Non-standard phone/ID formats:** Unusual phone grouping (`98-7654-3210`) or regional STD codes outside metro prefixes (`0891-2554321`) can be missed, while 5+ character alphanumeric account sub-segments (`ACC-ALPHA-901`) exceed the `{2,4}` segment length in `AccountIdRecognizer`.

### Why Automated PII Detection Cannot Guarantee Complete Protection
- Statistical NER models and regex rules are probabilistic and finite—novel name spellings, typos, transliterations, domain slang, and unstructured identifiers (such as free-form addresses or contextual secrets) will always produce non-zero false negatives.
- Running locally prevents external API leakage, **but local execution alone does not make an application production-secure**. A production deployment still requires access control, TLS/encryption in transit and at rest, audit governance, strict retention controls, and human-in-the-loop review for high-risk workflows.
