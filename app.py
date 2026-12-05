"""Streamlit application for local PII detection, redaction, batch processing, and evaluation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    DEFAULT_ANONYMIZATION_METHOD,
    DEFAULT_CONFIDENCE_THRESHOLD,
    ENTITY_BORDER_COLORS,
    ENTITY_LABELS,
    GROUND_TRUTH_PATH,
    REDACTION_METHODS,
    SUPPORTED_ENTITIES,
    SYNTHETIC_CSV_PATH,
)
from services.analyzer import PIIDetectionService
from services.anonymizer import PIIAnonymizationService
from services.batch_processor import BatchProcessingSummary, process_dataframe
from services.evaluation import EvaluationReport, evaluate_detector, load_and_validate_ground_truth
from utils.export_utils import dataframe_to_csv_bytes, prepare_redacted_export_df
from utils.text_utils import render_highlighted_text_html, render_redacted_text_html, safe_error_summary

st.set_page_config(
    page_title="Sensitive Data Detector | Presidio PII Redaction",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, light business styling without dark backgrounds or purple gradients
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #111827;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E5E7EB;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 12px 16px;
        }
        .sdd-section-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 16px;
        }
        .sdd-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading local Presidio & spaCy NLP engine...")
def get_services() -> tuple[PIIDetectionService, PIIAnonymizationService]:
    """Initialize and cache Presidio Analyzer and Anonymizer services locally."""
    return PIIDetectionService(), PIIAnonymizationService()


@st.cache_data(show_spinner="Running ground-truth evaluation...")
def get_cached_evaluation(
    selected_entities: tuple[str, ...],
    threshold: float,
) -> EvaluationReport:
    """Run evaluation on the local synthetic ground-truth dataset."""
    detector, _ = get_services()
    records = load_and_validate_ground_truth(GROUND_TRUTH_PATH)
    return evaluate_detector(
        detector=detector,
        records=records,
        entities=selected_entities,
        confidence_threshold=threshold,
    )


def _init_session_state(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
) -> None:
    """Initialize session state with a real baseline run on the synthetic dataset."""
    if "active_batch_summary" not in st.session_state:
        if SYNTHETIC_CSV_PATH.exists():
            sample_df = pd.read_csv(SYNTHETIC_CSV_PATH)
            st.session_state["active_batch_summary"] = process_dataframe(
                df=sample_df,
                text_column="text",
                id_column="record_id",
                detector=detector,
                anonymizer=anonymizer,
                entities=SUPPORTED_ENTITIES,
                anonymize_entities=SUPPORTED_ENTITIES,
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                redaction_method=DEFAULT_ANONYMIZATION_METHOD,
            )
            st.session_state["active_batch_source"] = "Synthetic Support Dataset (120 records)"
            st.session_state["active_batch_preview_texts"] = sample_df["text"].astype(str).tolist()
        else:
            st.session_state["active_batch_summary"] = None
            st.session_state["active_batch_source"] = "No batch processed yet"
            st.session_state["active_batch_preview_texts"] = []

    if "single_runs" not in st.session_state:
        st.session_state["single_runs"] = []
    if "last_single_result" not in st.session_state:
        st.session_state["last_single_result"] = None


def _combine_session_metrics(
    batch_summary: BatchProcessingSummary | None,
    single_runs: list[dict[str, object]],
) -> dict[str, object]:
    """Aggregate actual execution counts from active batch and single-text runs."""
    entity_counts: dict[str, int] = {e: 0 for e in SUPPORTED_ENTITIES}
    total_records = 0
    records_with_pii = 0
    total_entities = 0
    total_redactions = 0

    if batch_summary is not None:
        total_records += batch_summary.succeeded_records
        records_with_pii += batch_summary.records_with_pii
        total_entities += batch_summary.total_entities_detected
        total_redactions += batch_summary.total_redactions_performed
        for k, v in batch_summary.entity_counts_by_type.items():
            entity_counts[k] = entity_counts.get(k, 0) + v

    for run in single_runs:
        total_records += 1
        if int(run["entity_count"]) > 0:
            records_with_pii += 1
        total_entities += int(run["entity_count"])
        total_redactions += int(run["redactions_performed"])
        for k, v in run["counts_by_type"].items():
            entity_counts[k] = entity_counts.get(k, 0) + int(v)

    return {
        "total_records": total_records,
        "records_with_pii": records_with_pii,
        "total_entities": total_entities,
        "total_redactions": total_redactions,
        "entity_counts": entity_counts,
    }


def render_sidebar(detector: PIIDetectionService) -> tuple[str, tuple[str, ...], float, str, bool]:
    """Render navigation and shared detection/redaction controls."""
    st.sidebar.title("Sensitive Data Detector")
    st.sidebar.caption("Local PII Detection & Redaction (Microsoft Presidio)")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Dashboard",
            "Single Text Detection",
            "Batch CSV Processing",
            "Detection Analysis",
            "Evaluation",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Detection & Redaction Settings")

    selected_entities = tuple(
        st.sidebar.multiselect(
            "PII Categories",
            options=list(SUPPORTED_ENTITIES),
            default=list(SUPPORTED_ENTITIES),
            format_func=lambda e: f"{e} ({ENTITY_LABELS.get(e, e)})",
        )
    )

    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=DEFAULT_CONFIDENCE_THRESHOLD,
        step=0.05,
        help="Minimum Presidio confidence score required to report or redact an entity.",
    )

    redaction_method = st.sidebar.selectbox(
        "Redaction Method",
        options=list(REDACTION_METHODS.keys()),
        index=list(REDACTION_METHODS.keys()).index(DEFAULT_ANONYMIZATION_METHOD),
        format_func=lambda m: REDACTION_METHODS[m],
    )

    partial_mask = False
    if redaction_method == "mask":
        partial_mask = st.sidebar.checkbox(
            "Partial mask for Phone & Account ID",
            value=False,
            help="Masks leading characters while preserving at most the trailing suffix on longer IDs/numbers.",
        )

    st.sidebar.divider()
    st.sidebar.caption(
        f"Engine: Presidio + spaCy (`{detector.model_name}`)\n\n"
        "Mode: 100% local processing. Uploaded inputs are not saved to disk."
    )

    return page, selected_entities, confidence_threshold, redaction_method, partial_mask


def render_dashboard_page() -> None:
    """Render Page A: Dashboard."""
    st.header("PII Detection & Redaction Dashboard")
    batch_summary: BatchProcessingSummary | None = st.session_state.get("active_batch_summary")
    single_runs: list[dict[str, object]] = st.session_state.get("single_runs", [])
    source_label = st.session_state.get("active_batch_source", "None")

    metrics = _combine_session_metrics(batch_summary, single_runs)
    st.markdown(
        f"<span class='sdd-badge'>Active Batch Source: {source_label}</span> "
        f"<span class='sdd-badge'>Single-Text Checks in Session: {len(single_runs)}</span>",
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records Processed", metrics["total_records"])
    c2.metric("Total PII Entities Detected", metrics["total_entities"])
    c3.metric("Records Containing PII", metrics["records_with_pii"])
    c4.metric("Total Redactions Performed", metrics["total_redactions"])

    entity_counts: dict[str, int] = metrics["entity_counts"]
    counts_df = pd.DataFrame(
        [
            {
                "Entity Type": k,
                "Label": ENTITY_LABELS.get(k, k),
                "Detections": v,
                "Color": ENTITY_BORDER_COLORS.get(k, "#2563EB"),
            }
            for k, v in entity_counts.items()
        ]
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Detection Count by Category")
        fig_bar = px.bar(
            counts_df,
            x="Entity Type",
            y="Detections",
            text="Detections",
            color="Entity Type",
            color_discrete_map=ENTITY_BORDER_COLORS,
            template="plotly_white",
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(showlegend=False, margin=dict(t=24, b=24, l=16, r=16), height=360)
        st.plotly_chart(fig_bar, width="stretch")

    with col_right:
        st.subheader("Entity Distribution")
        nonzero = counts_df[counts_df["Detections"] > 0]
        if not nonzero.empty:
            fig_pie = px.pie(
                nonzero,
                names="Entity Type",
                values="Detections",
                color="Entity Type",
                color_discrete_map=ENTITY_BORDER_COLORS,
                hole=0.42,
                template="plotly_white",
            )
            fig_pie.update_layout(margin=dict(t=24, b=24, l=16, r=16), height=360)
            st.plotly_chart(fig_pie, width="stretch")
        else:
            st.info("No PII detections recorded yet with current filters.")

    st.subheader("Category Breakdown")
    total_det = max(int(metrics["total_entities"]), 1)
    counts_df["Share (%)"] = (counts_df["Detections"] / total_det * 100).round(2)
    st.dataframe(
        counts_df[["Entity Type", "Label", "Detections", "Share (%)"]],
        width="stretch",
        hide_index=True,
    )


def render_single_text_page(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
    selected_entities: tuple[str, ...],
    confidence_threshold: float,
    redaction_method: str,
    partial_mask: bool,
) -> None:
    """Render Page B: Single Text Detection."""
    st.header("Single Text Detection & Redaction")
    st.write(
        "Inspect individual customer support messages locally before forwarding them to "
        "analytics pipelines or external tools."
    )

    presets = {
        "Formal Multi-PII Ticket": (
            "Dear Support Team, my name is Rahul Sharma and my account ACC-2026-001 "
            "has been billed twice. Please reach me at rahul.sharma@example.com or "
            "+91 9876543210. I am writing from Pune, Maharashtra."
        ),
        "Informal Support Chat": (
            "hi team pls check cust id CUST-102938 login broken!! call me 98765 43210 "
            "or email priya.nair@samplemail.in - Priya Nair, Kochi"
        ),
        "Ambiguous / Non-PII Ticket": (
            "Order #ORD-99812 has been stuck for 48 hours. We will mark this resolved "
            "by April and verify Invoice INV-2026-091 for Rs 4,500."
        ),
    }

    pcols = st.columns(3)
    for col, (label, sample_text) in zip(pcols, presets.items()):
        if col.button(f"Load: {label}", width="stretch"):
            st.session_state["single_input_text"] = sample_text

    if "single_input_text" not in st.session_state:
        st.session_state["single_input_text"] = presets["Formal Multi-PII Ticket"]

    input_text = st.text_area(
        "Customer Support Message",
        key="single_input_text",
        height=140,
        placeholder="Paste or type a synthetic customer support message...",
    )

    anonymize_entities = st.multiselect(
        "Entities to Anonymize",
        options=list(selected_entities),
        default=list(selected_entities),
        help="You can detect all categories while redacting only a chosen subset.",
    )

    if st.button("Detect PII", type="primary"):
        if not selected_entities:
            st.warning("Select at least one PII category in the sidebar.")
        else:
            detection = detector.detect(
                text=input_text,
                entities=selected_entities,
                confidence_threshold=confidence_threshold,
            )
            anon = anonymizer.anonymize(
                text=input_text,
                detected_entities=detection.entities,
                method=redaction_method,
                entities_to_anonymize=anonymize_entities,
                partial_mask=partial_mask,
            )
            st.session_state["last_single_result"] = (detection, anon)
            st.session_state["single_runs"].append(
                {
                    "entity_count": detection.entity_count,
                    "redactions_performed": anon.redactions_performed,
                    "counts_by_type": detection.counts_by_type(),
                }
            )

    last_res = st.session_state.get("last_single_result")
    if last_res is not None:
        detection, anon = last_res
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Detected Entities", detection.entity_count)
        m2.metric("Redactions Applied", anon.redactions_performed)
        m3.metric("Threshold", f"{detection.confidence_threshold:.2f}")

        if anon.unredacted_selected_spans:
            st.warning(
                "Some selected spans still appeared verbatim in the redacted output "
                f"({len(anon.unredacted_selected_spans)} span(s))."
            )

        left, right = st.columns(2)
        with left:
            st.subheader("Original Text (Highlighted Spans)")
            st.markdown(
                render_highlighted_text_html(detection.original_text, detection.entities),
                unsafe_allow_html=True,
            )
        with right:
            st.subheader(f"Redacted Output ({anon.method})")
            st.markdown(
                render_redacted_text_html(anon.redacted_text),
                unsafe_allow_html=True,
            )
            st.text_area(
                "Plain Redacted Text",
                value=anon.redacted_text,
                height=100,
                disabled=True,
            )

        st.subheader("Detected Entities")
        if detection.entities:
            ent_df = pd.DataFrame(
                [
                    {
                        "Entity Type": e.entity_type,
                        "Detected Value": e.text,
                        "Confidence Score": e.score,
                        "Start": e.start,
                        "End": e.end,
                        "Recognizer": e.recognizer_name,
                    }
                    for e in detection.entities
                ]
            )
            st.dataframe(ent_df, width="stretch", hide_index=True)
        else:
            st.info("No PII entities detected above the selected confidence threshold.")


def render_batch_csv_page(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
    selected_entities: tuple[str, ...],
    confidence_threshold: float,
    redaction_method: str,
    partial_mask: bool,
) -> None:
    """Render Page C: Batch CSV Processing."""
    st.header("Batch CSV Processing")
    st.write(
        "Upload a CSV file to detect and redact PII across every row. Empty or invalid rows "
        "are reported without stopping the batch, and raw uploads are never saved to disk."
    )

    col_up, col_sample = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    with col_sample:
        st.write("")
        st.write("")
        use_sample = st.button("Load Synthetic CSV (120 rows)", width="stretch")

    df_input: pd.DataFrame | None = None
    source_name = ""

    if uploaded_file is not None:
        try:
            df_input = pd.read_csv(uploaded_file)
            source_name = f"Uploaded CSV ({uploaded_file.name})"
        except Exception as exc:  # noqa: BLE001
            st.error(f"Unable to parse CSV file ({safe_error_summary(exc)}).")
            return
    elif use_sample and SYNTHETIC_CSV_PATH.exists():
        df_input = pd.read_csv(SYNTHETIC_CSV_PATH)
        source_name = "Synthetic Support Dataset (120 records)"
        st.session_state["loaded_batch_df"] = df_input
        st.session_state["loaded_batch_name"] = source_name

    if df_input is None and "loaded_batch_df" in st.session_state:
        df_input = st.session_state["loaded_batch_df"]
        source_name = st.session_state.get("loaded_batch_name", "Loaded CSV")

    if df_input is not None:
        st.caption(f"Loaded: **{source_name}** — {len(df_input)} rows, {len(df_input.columns)} columns.")
        c_txt, c_id = st.columns(2)
        default_text_idx = list(df_input.columns).index("text") if "text" in df_input.columns else 0
        text_col = c_txt.selectbox("Select Text Column", options=list(df_input.columns), index=default_text_idx)

        id_options = ["<Row Index>"] + list(df_input.columns)
        default_id_idx = id_options.index("record_id") if "record_id" in id_options else 0
        id_choice = c_id.selectbox("Select Record ID Column", options=id_options, index=default_id_idx)
        id_col = None if id_choice == "<Row Index>" else id_choice

        if st.button("Process Batch CSV", type="primary"):
            if not selected_entities:
                st.warning("Select at least one PII category in the sidebar.")
            else:
                with st.spinner("Processing batch rows with Presidio..."):
                    summary = process_dataframe(
                        df=df_input,
                        text_column=text_col,
                        id_column=id_col,
                        detector=detector,
                        anonymizer=anonymizer,
                        entities=selected_entities,
                        anonymize_entities=selected_entities,
                        confidence_threshold=confidence_threshold,
                        redaction_method=redaction_method,
                        partial_mask=partial_mask,
                    )
                st.session_state["active_batch_summary"] = summary
                st.session_state["active_batch_source"] = source_name
                st.session_state["active_batch_preview_texts"] = [
                    "" if pd.isna(v) else str(v) for v in df_input[text_col].tolist()
                ]

    summary: BatchProcessingSummary | None = st.session_state.get("active_batch_summary")
    if summary is not None:
        st.divider()
        st.subheader("Batch Execution Results")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Rows", summary.total_records)
        k2.metric("Succeeded", summary.succeeded_records)
        k3.metric("Failed / Invalid", summary.failed_records)
        k4.metric("Records with PII", summary.records_with_pii)
        k5.metric("Total Redactions", summary.total_redactions_performed)

        failed_df = summary.results_df[summary.results_df["status"] == "failed"]
        if not failed_df.empty:
            st.warning(f"{len(failed_df)} row(s) could not be processed and were reported without halting the batch.")
            st.dataframe(failed_df[["record_id", "status", "error"]], width="stretch", hide_index=True)

        tab_res, tab_cmp = st.tabs(["Redacted Output Table", "Before vs After Comparison (In-Memory)"])
        with tab_res:
            st.dataframe(summary.results_df, width="stretch", hide_index=True)
            export_df = prepare_redacted_export_df(summary.results_df)
            st.download_button(
                label="Download Redacted Results CSV",
                data=dataframe_to_csv_bytes(export_df),
                file_name="redacted_results.csv",
                mime="text/csv",
                type="primary",
            )
            st.caption("Exported CSV contains only `record_id`, `redacted_text`, and entity metadata — raw unredacted inputs are excluded.")

        with tab_cmp:
            preview_texts: list[str] = st.session_state.get("active_batch_preview_texts", [])
            if len(preview_texts) == len(summary.results_df):
                cmp_df = pd.DataFrame(
                    {
                        "record_id": summary.results_df["record_id"],
                        "original_text": preview_texts,
                        "redacted_text": summary.results_df["redacted_text"],
                        "detected_entity_count": summary.results_df["detected_entity_count"],
                        "detected_entity_types": summary.results_df["detected_entity_types"],
                    }
                )
                st.dataframe(cmp_df.head(50), width="stretch", hide_index=True)
            else:
                st.info("Run a batch on this page to view side-by-side before-and-after comparison.")


def render_analysis_page(
    selected_entities: tuple[str, ...],
    confidence_threshold: float,
) -> None:
    """Render Page D: Detection Analysis."""
    st.header("Detection Analysis")
    summary: BatchProcessingSummary | None = st.session_state.get("active_batch_summary")
    if summary is None:
        st.info("Process a batch CSV or synthetic dataset first to inspect detection analytics.")
        return

    st.caption(f"Analyzing execution results from: **{st.session_state.get('active_batch_source', '')}**")

    det_df = pd.DataFrame(summary.detections_records)
    counts_df = pd.DataFrame(
        [
            {"Entity Type": k, "Detections": v}
            for k, v in summary.entity_counts_by_type.items()
        ]
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Entity Counts by Category")
        fig_cat = px.bar(
            counts_df,
            x="Entity Type",
            y="Detections",
            text="Detections",
            color="Entity Type",
            color_discrete_map=ENTITY_BORDER_COLORS,
            template="plotly_white",
        )
        fig_cat.update_traces(textposition="outside")
        fig_cat.update_layout(showlegend=False, height=360, margin=dict(t=24, b=24))
        st.plotly_chart(fig_cat, width="stretch")

    with col2:
        st.subheader("Entity Confidence Distribution")
        if not det_df.empty:
            fig_conf = px.box(
                det_df,
                x="entity_type",
                y="score",
                color="entity_type",
                points="all",
                color_discrete_map=ENTITY_BORDER_COLORS,
                labels={"entity_type": "Entity Type", "score": "Confidence Score"},
                template="plotly_white",
            )
            fig_conf.update_layout(showlegend=False, height=360, margin=dict(t=24, b=24), yaxis_range=[0, 1.05])
            st.plotly_chart(fig_conf, width="stretch")
        else:
            st.info("No entity detections available for confidence distribution.")

    st.subheader("Records with Highest PII Entity Counts")
    top_df = (
        summary.results_df.sort_values(by="detected_entity_count", ascending=False)
        .head(12)
        .copy()
    )
    fig_top = px.bar(
        top_df,
        x="detected_entity_count",
        y="record_id",
        orientation="h",
        text="detected_entity_count",
        labels={"detected_entity_count": "Detected Entities", "record_id": "Record ID"},
        template="plotly_white",
    )
    fig_top.update_traces(marker_color="#2563EB", textposition="outside")
    fig_top.update_layout(yaxis=dict(autorange="reversed"), height=380, margin=dict(t=20, b=20))
    st.plotly_chart(fig_top, width="stretch")

    st.subheader("Detection Results by Record")
    filter_pii_only = st.checkbox("Show only records with detected PII", value=False)
    view_df = summary.results_df
    if filter_pii_only:
        view_df = view_df[view_df["detected_entity_count"] > 0]
    st.dataframe(
        view_df[
            [
                "record_id",
                "detected_entity_count",
                "detected_entity_types",
                "detected_entities_detail",
                "redactions_performed",
                "status",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    st.subheader("False-Positive & False-Negative Examples (Evaluation Dataset)")
    if GROUND_TRUTH_PATH.exists() and selected_entities:
        report = get_cached_evaluation(selected_entities, confidence_threshold)
        fp_col, fn_col = st.columns(2)
        with fp_col:
            st.markdown("**False Positives (Exact Span Criterion)**")
            if report.fp_examples:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "record_id": x.record_id,
                                "entity_type": x.entity_type,
                                "predicted_span": x.text_span,
                                "score": x.score,
                            }
                            for x in report.fp_examples[:15]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.success("No false positives at the current threshold.")
        with fn_col:
            st.markdown("**False Negatives (Exact Span Criterion)**")
            if report.fn_examples:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "record_id": x.record_id,
                                "entity_type": x.entity_type,
                                "missed_span": x.text_span,
                            }
                            for x in report.fn_examples[:15]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.success("No false negatives at the current threshold.")


def render_evaluation_page(
    selected_entities: tuple[str, ...],
    confidence_threshold: float,
) -> None:
    """Render Page E: Ground-Truth Evaluation."""
    st.header("Detection Quality Evaluation")
    if not GROUND_TRUTH_PATH.exists():
        st.error("Ground-truth dataset not found. Run `python -m data.generate_dataset` first.")
        return
    if not selected_entities:
        st.warning("Select at least one PII category in the sidebar to run evaluation.")
        return

    report = get_cached_evaluation(selected_entities, confidence_threshold)

    st.info(
        "**Evaluation Methodology & Limitations:** Primary metrics use **exact entity type and character-span "
        "matching** (`(entity_type, start, end)`). Secondary overlap-based matching (1-to-1 same-type span overlap) "
        "is shown for boundary diagnostics. Results are measured strictly on the 120-record synthetic dataset and "
        "do **not** guarantee equivalent real-world performance or complete PII removal."
    )

    st.subheader(f"Overall Metrics (Exact Span Match @ Threshold {report.confidence_threshold:.2f})")
    oe = report.overall_exact
    r1_c1, r1_c2, r1_c3 = st.columns(3)
    r1_c1.metric("Precision", f"{oe.precision:.4f}")
    r1_c2.metric("Recall", f"{oe.recall:.4f}")
    r1_c3.metric("F1 Score", f"{oe.f1_score:.4f}")

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    r2_c1.metric("True Positives", oe.true_positives)
    r2_c2.metric("False Positives", oe.false_positives)
    r2_c3.metric("False Negatives", oe.false_negatives)

    oo = report.overall_overlap
    st.caption(
        f"Secondary Diagnostic — Overlap-Based Match (1-to-1 same entity type): "
        f"Precision={oo.precision:.4f}, Recall={oo.recall:.4f}, F1={oo.f1_score:.4f} "
        f"(TP={oo.true_positives}, FP={oo.false_positives}, FN={oo.false_negatives})"
    )

    st.subheader("Per-Entity Performance (Exact Span Match)")
    per_ent_rows = [
        {
            "Entity Type": m.entity_type,
            "Support": m.support,
            "TP": m.true_positives,
            "FP": m.false_positives,
            "FN": m.false_negatives,
            "Precision": m.precision,
            "Recall": m.recall,
            "F1 Score": m.f1_score,
        }
        for m in report.per_entity_exact.values()
    ]
    per_ent_df = pd.DataFrame(per_ent_rows)

    c_tbl, c_fig = st.columns([1.2, 1])
    with c_tbl:
        st.dataframe(per_ent_df, width="stretch", hide_index=True)
    with c_fig:
        melted = per_ent_df.melt(
            id_vars="Entity Type",
            value_vars=["Precision", "Recall", "F1 Score"],
            var_name="Metric",
            value_name="Score",
        )
        fig = px.bar(
            melted,
            x="Entity Type",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_sequence=["#2563EB", "#0D9488", "#475569"],
            template="plotly_white",
        )
        fig.update_layout(yaxis_range=[0, 1.08], height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig, width="stretch")

    with st.expander("Secondary Diagnostic: Per-Entity Overlap-Based Metrics"):
        ov_df = pd.DataFrame(
            [
                {
                    "Entity Type": m.entity_type,
                    "Support": m.support,
                    "TP": m.true_positives,
                    "FP": m.false_positives,
                    "FN": m.false_negatives,
                    "Precision": m.precision,
                    "Recall": m.recall,
                    "F1 Score": m.f1_score,
                }
                for m in report.per_entity_overlap.values()
            ]
        )
        st.dataframe(ov_df, width="stretch", hide_index=True)

    st.subheader("Inspection Examples")
    tab_fp, tab_fn, tab_tp = st.tabs(
        [
            f"False Positives ({len(report.fp_examples)})",
            f"False Negatives ({len(report.fn_examples)})",
            f"True Positives ({len(report.tp_examples)})",
        ]
    )

    with tab_fp:
        if report.fp_examples:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "record_id": x.record_id,
                            "entity_type": x.entity_type,
                            "predicted_span": x.text_span,
                            "start": x.start,
                            "end": x.end,
                            "score": x.score,
                            "message": x.message_text,
                        }
                        for x in report.fp_examples
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.success("No false-positive predictions under the current configuration.")

    with tab_fn:
        if report.fn_examples:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "record_id": x.record_id,
                            "entity_type": x.entity_type,
                            "missed_span": x.text_span,
                            "start": x.start,
                            "end": x.end,
                            "message": x.message_text,
                        }
                        for x in report.fn_examples
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.success("No false-negative misses under the current configuration.")

    with tab_tp:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "record_id": x.record_id,
                        "entity_type": x.entity_type,
                        "detected_span": x.text_span,
                        "start": x.start,
                        "end": x.end,
                        "score": x.score,
                        "message": x.message_text,
                    }
                    for x in report.tp_examples[:40]
                ]
            ),
            width="stretch",
            hide_index=True,
        )


def main() -> None:
    detector, anonymizer = get_services()
    _init_session_state(detector, anonymizer)
    page, selected_entities, confidence_threshold, redaction_method, partial_mask = render_sidebar(detector)

    if page == "Dashboard":
        render_dashboard_page()
    elif page == "Single Text Detection":
        render_single_text_page(
            detector,
            anonymizer,
            selected_entities,
            confidence_threshold,
            redaction_method,
            partial_mask,
        )
    elif page == "Batch CSV Processing":
        render_batch_csv_page(
            detector,
            anonymizer,
            selected_entities,
            confidence_threshold,
            redaction_method,
            partial_mask,
        )
    elif page == "Detection Analysis":
        render_analysis_page(selected_entities, confidence_threshold)
    elif page == "Evaluation":
        render_evaluation_page(selected_entities, confidence_threshold)


if __name__ == "__main__":
    main()
