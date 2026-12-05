"""Ground-truth evaluation service for PII detection quality."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from config import DEFAULT_CONFIDENCE_THRESHOLD, GROUND_TRUTH_PATH, SUPPORTED_ENTITIES
from services.analyzer import DetectedEntity, PIIDetectionService


@dataclass(frozen=True)
class GroundTruthEntity:
    """Validated ground-truth annotation span."""

    entity_type: str
    start: int
    end: int
    expected_value: str


@dataclass(frozen=True)
class GroundTruthRecord:
    """A single annotated message from the evaluation dataset."""

    record_id: str
    text: str
    entities: tuple[GroundTruthEntity, ...]


@dataclass(frozen=True)
class EntityMetrics:
    """Precision, recall, F1 and counts for one entity type or overall."""

    entity_type: str
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    support: int


@dataclass(frozen=True)
class EvaluationExample:
    """Concrete TP, FP, or FN example for diagnostic inspection."""

    kind: str  # "TP" | "FP" | "FN"
    record_id: str
    entity_type: str
    text_span: str
    start: int
    end: int
    score: float | None
    message_text: str


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation output comparing exact-span and overlap diagnostics."""

    total_records: int
    confidence_threshold: float
    overall_exact: EntityMetrics
    per_entity_exact: dict[str, EntityMetrics]
    overall_overlap: EntityMetrics
    per_entity_overlap: dict[str, EntityMetrics]
    tp_examples: list[EvaluationExample]
    fp_examples: list[EvaluationExample]
    fn_examples: list[EvaluationExample]
    per_record_summary: list[dict[str, object]]


def load_and_validate_ground_truth(
    path: Path = GROUND_TRUTH_PATH,
) -> list[GroundTruthRecord]:
    """Load ``ground_truth.json`` and verify every character span offset."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records: list[GroundTruthRecord] = []

    for item in raw:
        record_id = str(item["record_id"])
        text = str(item["text"])
        validated: list[GroundTruthEntity] = []
        for ann in item.get("entities", []):
            entity_type = str(ann["entity_type"])
            start = int(ann["start"])
            end = int(ann["end"])
            expected_value = str(ann["expected_value"])
            if start < 0 or end > len(text) or start >= end:
                raise ValueError(
                    f"Invalid offset [{start}:{end}] in record {record_id} (len={len(text)})."
                )
            actual_slice = text[start:end]
            if actual_slice != expected_value:
                raise ValueError(
                    f"Offset mismatch in record {record_id}: "
                    f"expected {expected_value!r}, got {actual_slice!r}."
                )
            validated.append(
                GroundTruthEntity(
                    entity_type=entity_type,
                    start=start,
                    end=end,
                    expected_value=expected_value,
                )
            )
        records.append(
            GroundTruthRecord(
                record_id=record_id,
                text=text,
                entities=tuple(validated),
            )
        )
    return records


def _compute_prf(
    label: str, tp: int, fp: int, fn: int
) -> EntityMetrics:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return EntityMetrics(
        entity_type=label,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        support=tp + fn,
    )


def _match_overlap_one_to_one(
    preds: Sequence[DetectedEntity],
    truths: Sequence[GroundTruthEntity],
) -> tuple[int, int, int]:
    """Greedy 1-to-1 overlap matching for secondary diagnostic evaluation."""
    candidates: list[tuple[int, int, int]] = []
    for p_idx, p in enumerate(preds):
        for t_idx, t in enumerate(truths):
            if p.entity_type != t.entity_type:
                continue
            overlap = min(p.end, t.end) - max(p.start, t.start)
            if overlap > 0:
                candidates.append((overlap, p_idx, t_idx))

    candidates.sort(key=lambda item: -item[0])
    matched_p: set[int] = set()
    matched_t: set[int] = set()
    for _, p_idx, t_idx in candidates:
        if p_idx not in matched_p and t_idx not in matched_t:
            matched_p.add(p_idx)
            matched_t.add(t_idx)

    tp = len(matched_p)
    fp = len(preds) - tp
    fn = len(truths) - tp
    return tp, fp, fn


def evaluate_detector(
    detector: PIIDetectionService,
    records: Sequence[GroundTruthRecord],
    entities: Iterable[str] | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> EvaluationReport:
    """Evaluate Presidio detections against ground truth using exact & overlap matching."""
    selected = tuple(e for e in (entities or SUPPORTED_ENTITIES) if e in SUPPORTED_ENTITIES)

    exact_counts: dict[str, dict[str, int]] = {
        e: {"tp": 0, "fp": 0, "fn": 0} for e in selected
    }
    overlap_counts: dict[str, dict[str, int]] = {
        e: {"tp": 0, "fp": 0, "fn": 0} for e in selected
    }

    tp_examples: list[EvaluationExample] = []
    fp_examples: list[EvaluationExample] = []
    fn_examples: list[EvaluationExample] = []
    per_record_summary: list[dict[str, object]] = []

    for rec in records:
        detection = detector.detect(
            text=rec.text,
            entities=selected,
            confidence_threshold=confidence_threshold,
        )
        preds = [p for p in detection.entities if p.entity_type in selected]
        truths = [t for t in rec.entities if t.entity_type in selected]

        pred_map = {(p.entity_type, p.start, p.end): p for p in preds}
        truth_map = {(t.entity_type, t.start, t.end): t for t in truths}

        rec_tp = 0
        rec_fp = 0
        rec_fn = 0

        for key, pred in pred_map.items():
            if key in truth_map:
                exact_counts[pred.entity_type]["tp"] += 1
                rec_tp += 1
                tp_examples.append(
                    EvaluationExample(
                        kind="TP",
                        record_id=rec.record_id,
                        entity_type=pred.entity_type,
                        text_span=pred.text,
                        start=pred.start,
                        end=pred.end,
                        score=pred.score,
                        message_text=rec.text,
                    )
                )
            else:
                exact_counts[pred.entity_type]["fp"] += 1
                rec_fp += 1
                fp_examples.append(
                    EvaluationExample(
                        kind="FP",
                        record_id=rec.record_id,
                        entity_type=pred.entity_type,
                        text_span=pred.text,
                        start=pred.start,
                        end=pred.end,
                        score=pred.score,
                        message_text=rec.text,
                    )
                )

        for key, truth in truth_map.items():
            if key not in pred_map:
                exact_counts[truth.entity_type]["fn"] += 1
                rec_fn += 1
                fn_examples.append(
                    EvaluationExample(
                        kind="FN",
                        record_id=rec.record_id,
                        entity_type=truth.entity_type,
                        text_span=truth.expected_value,
                        start=truth.start,
                        end=truth.end,
                        score=None,
                        message_text=rec.text,
                    )
                )

        # Secondary overlap-based diagnostic per entity type
        for entity_type in selected:
            p_sub = [p for p in preds if p.entity_type == entity_type]
            t_sub = [t for t in truths if t.entity_type == entity_type]
            o_tp, o_fp, o_fn = _match_overlap_one_to_one(p_sub, t_sub)
            overlap_counts[entity_type]["tp"] += o_tp
            overlap_counts[entity_type]["fp"] += o_fp
            overlap_counts[entity_type]["fn"] += o_fn

        per_record_summary.append(
            {
                "record_id": rec.record_id,
                "ground_truth_count": len(truths),
                "predicted_count": len(preds),
                "exact_tp": rec_tp,
                "exact_fp": rec_fp,
                "exact_fn": rec_fn,
            }
        )

    per_entity_exact = {
        e: _compute_prf(
            e,
            exact_counts[e]["tp"],
            exact_counts[e]["fp"],
            exact_counts[e]["fn"],
        )
        for e in selected
    }
    overall_exact = _compute_prf(
        "OVERALL",
        sum(c["tp"] for c in exact_counts.values()),
        sum(c["fp"] for c in exact_counts.values()),
        sum(c["fn"] for c in exact_counts.values()),
    )

    per_entity_overlap = {
        e: _compute_prf(
            e,
            overlap_counts[e]["tp"],
            overlap_counts[e]["fp"],
            overlap_counts[e]["fn"],
        )
        for e in selected
    }
    overall_overlap = _compute_prf(
        "OVERALL",
        sum(c["tp"] for c in overlap_counts.values()),
        sum(c["fp"] for c in overlap_counts.values()),
        sum(c["fn"] for c in overlap_counts.values()),
    )

    return EvaluationReport(
        total_records=len(records),
        confidence_threshold=confidence_threshold,
        overall_exact=overall_exact,
        per_entity_exact=per_entity_exact,
        overall_overlap=overall_overlap,
        per_entity_overlap=per_entity_overlap,
        tp_examples=tp_examples,
        fp_examples=fp_examples,
        fn_examples=fn_examples,
        per_record_summary=per_record_summary,
    )
