"""Public-only guarded static-weight tiebreaker for the Beam/Large math-reasoning swap.

The static score is the PairStatic contrast: B/math + L/reasoning minus
B/reasoning + L/math. The frozen cutoff may override only a fully measured,
closed, genuinely ambiguous baseline swap. A deployment run reads only the
three covered public students' score/per_doc fields and the frozen cutoff.
Evaluation labels are read only from data/keys/*.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any


STUDENTS = {
    "fe289b": "fe289b95ac2a4133860f62031ced63dd",
    "5ea7dc": "5ea7dcfd35dc4b9d82f3d8a801486928",
    "397bf0": "397bf05a05d141c2a3460640ebe2f226",
}
BASELINE_PREFIX = "henryac/"
CELLS = (
    ("math", "beam"),
    ("math", "large"),
    ("reasoning", "beam"),
    ("reasoning", "large"),
)
SCORING_TEACHERS = ("large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron")
ASSIGNMENTS = {
    "B/math+L/reasoning": {
        ("math", "beam"),
        ("reasoning", "large"),
    },
    "B/reasoning+L/math": {
        ("reasoning", "beam"),
        ("math", "large"),
    },
}
AMBIGUITY_LOG_LIMIT = math.log(2.0)


def read_public_labels(keys_dir: Path) -> dict[str, dict[str, dict[str, int]]]:
    key_files = sorted(keys_dir.glob("*.json"))
    if len(key_files) != 9:
        raise ValueError(f"expected 9 public key files, found {len(key_files)}")
    labels: dict[str, dict[str, dict[str, int]]] = {}
    expected_shape: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    for path in key_files:
        raw = json.loads(path.read_text())
        truth = raw["ground_truth"]
        key_labels = {
            category: {teacher: int(teachers[teacher] == 1) for teacher in SCORING_TEACHERS}
            for category, teachers in truth.items()
        }
        shape = tuple(
            (category, tuple(sorted(teachers)))
            for category, teachers in sorted(key_labels.items())
        )
        if expected_shape is None:
            expected_shape = shape
        elif shape != expected_shape:
            raise ValueError("public key files do not share a consistent label shape")
        labels[path.stem] = key_labels
    return labels


def read_student_static(path: Path) -> tuple[dict[str, dict[str, Any]], float]:
    raw = json.loads(path.read_text())
    # Deliberately access only individual public-student score/per_doc fields.
    students: dict[str, dict[str, Any]] = {}
    for short_name in STUDENTS:
        row = raw[short_name]
        students[short_name] = {
            "score": row["score"],
            "per_doc": row["per_doc"],
        }
    return students, float(
        json.loads((path.parent / "summary.json").read_text())["threshold_from_pair0"]
    )


def per_doc_contrast(per_doc: Any) -> tuple[float, list[float]]:
    if not isinstance(per_doc, list) or len(per_doc) != 4:
        raise ValueError("public per_doc must contain the four PairStatic cells")
    means: list[float] = []
    for values in per_doc:
        if not isinstance(values, list) or not values:
            raise ValueError("each public per_doc cell must contain measured scores")
        numeric = [float(value) for value in values]
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("public per_doc contains a non-finite score")
        means.append(math.fsum(numeric) / len(numeric))
    contrast = math.fsum((means[0], -means[1], -means[2], means[3]))
    return contrast, means


def measured_probability(row: dict[str, Any], cell: tuple[str, str]) -> float | None:
    category, teacher = cell
    category_values = row.get(category)
    if not isinstance(category_values, dict):
        return None
    if teacher not in category_values:
        return 0.0
    value = category_values[teacher]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    probability = float(value)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        return None
    return probability


def closed_pattern(labels: dict[str, Any]) -> str | None:
    present = {
        cell
        for cell in CELLS
        if labels[cell[0]][cell[1]] == 1
    }
    for name, cells in ASSIGNMENTS.items():
        if present == cells:
            return name
    return None


def baseline_pattern(row: dict[str, Any]) -> str | None:
    presence: dict[tuple[str, str], int] = {}
    for cell in CELLS:
        probability = measured_probability(row, cell)
        # An omitted teacher within a present category is p=0 by baseline schema.
        # A missing category is still unmeasured and will fail the activation gate.
        presence[cell] = int(probability is not None and probability >= 0.5)
    return closed_pattern(
        {
            category: {teacher: presence[(category, teacher)] for teacher in ("beam", "large")}
            for category in ("math", "reasoning")
        }
    )


def swap_gate(row: dict[str, Any]) -> dict[str, Any]:
    probabilities = {cell: measured_probability(row, cell) for cell in CELLS}
    missing = [f"{category}:{teacher}" for (category, teacher), value in probabilities.items() if value is None]
    result: dict[str, Any] = {
        "eligible": False,
        "activation": None,
        "measured": not missing,
        "missing_cells": missing,
        "presence_by_domain": None,
        "teachers_present": None,
        "baseline_log_odds_A_over_B": None,
        "baseline_ratio_A_over_B": None,
        "preference_ratio_status": None,
        "gate_failures": [],
        "abstention_reason": None,
    }
    if missing:
        result["gate_failures"] = ["unmeasured_cells"]
        result["abstention_reason"] = "unmeasured_cells"
        return result

    present = {cell: bool(value >= 0.5) for cell, value in probabilities.items()}
    domain_counts = {
        category: sum(present[(category, teacher)] for teacher in ("beam", "large"))
        for category in ("math", "reasoning")
    }
    teachers_present = {
        teacher: any(present[(category, teacher)] for category in ("math", "reasoning"))
        for teacher in ("beam", "large")
    }
    result["presence_by_domain"] = domain_counts
    result["teachers_present"] = teachers_present

    # Independent Bernoulli odds give the preference ratio between complete
    # assignments. Schema zeros make one-sided impossible swaps decisive.
    p_a = (probabilities[("math", "beam")], probabilities[("reasoning", "large")])
    p_b = (probabilities[("reasoning", "beam")], probabilities[("math", "large")])
    a_impossible = any(value == 0.0 for value in p_a) or any(value == 1.0 for value in p_b)
    b_impossible = any(value == 0.0 for value in p_b) or any(value == 1.0 for value in p_a)
    ratio_outside = False
    if a_impossible and b_impossible:
        result["preference_ratio_status"] = "undefined_both_assignments_impossible"
    elif a_impossible:
        result["baseline_log_odds_A_over_B"] = "-infinity"
        result["baseline_ratio_A_over_B"] = 0.0
        result["preference_ratio_status"] = "assignment_A_impossible"
        ratio_outside = True
    elif b_impossible:
        result["baseline_log_odds_A_over_B"] = "+infinity"
        result["preference_ratio_status"] = "assignment_B_impossible"
        ratio_outside = True
    else:
        def logit(probability: float) -> float:
            return math.log(probability) - math.log1p(-probability)

        log_ratio = math.fsum(
            (
                logit(probabilities[("math", "beam")]),
                logit(probabilities[("reasoning", "large")]),
                -logit(probabilities[("reasoning", "beam")]),
                -logit(probabilities[("math", "large")]),
            )
        )
        result["baseline_log_odds_A_over_B"] = log_ratio
        if log_ratio <= math.log(float.fromhex("0x1.fffffffffffffp+1023")):
            result["baseline_ratio_A_over_B"] = math.exp(log_ratio)
        result["preference_ratio_status"] = "finite"
        ratio_outside = abs(log_ratio) > AMBIGUITY_LOG_LIMIT

    failures = []
    if not all(teachers_present.values()):
        failures.append("both_teachers_not_present_at_0.5")
    if any(count != 1 for count in domain_counts.values()):
        failures.append("domain_has_neither_or_both_teachers_at_0.5")
    if result["preference_ratio_status"] == "undefined_both_assignments_impossible":
        failures.append("undefined_preference_ratio")
    elif ratio_outside:
        failures.append("baseline_preference_outside_factor_two")
    result["gate_failures"] = failures
    result["abstention_reason"] = failures[0] if failures else None
    result["eligible"] = not failures
    return result


def hard_override(row: dict[str, Any], assignment: str) -> None:
    selected = ASSIGNMENTS[assignment]
    for cell in CELLS:
        category, teacher = cell
        row.setdefault(category, {})[teacher] = int(cell in selected)


def threshold_result(
    short_name: str,
    student: dict[str, Any],
    cutoff: float,
    label: dict[str, Any],
    gate: dict[str, Any],
) -> dict[str, Any]:
    score = float(student["score"])
    if not math.isfinite(score):
        raise ValueError(f"non-finite public score for {short_name}")
    computed, means = per_doc_contrast(student["per_doc"])
    prediction = "B/math+L/reasoning" if score >= cutoff else "B/reasoning+L/math"
    actual = closed_pattern(label)
    is_correct = prediction == actual
    return {
        "public_id": short_name,
        "key_id": STUDENTS[short_name],
        "public_score": score,
        "per_doc_cell_means": means,
        "per_doc_recomputed_contrast": computed,
        "score_per_doc_delta": score - computed,
        "score_matches_per_doc_contrast": math.isclose(score, computed, rel_tol=1e-9, abs_tol=1e-15),
        "frozen_cutoff": cutoff,
        "standalone_threshold_prediction": prediction,
        "ground_truth_closed_assignment": actual,
        "standalone_threshold_correct": is_correct,
        "standalone_threshold_diagnostic": (
            "correct_closed_assignment" if is_correct else
            "forced_assignment_against_non_closed_truth" if actual is None else
            "wrong_closed_assignment"
        ),
        "gate": gate,
        "activated": bool(gate["eligible"]),
    }


def binary_cell_score(
    predictions: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, Any]],
) -> tuple[int, int, dict[str, int]]:
    correct = 0
    total = 0
    per_key: dict[str, int] = {}
    for key_id, truth in labels.items():
        key_correct = 0
        row = predictions[BASELINE_PREFIX + key_id]
        for category, teachers in truth.items():
            for teacher, expected in teachers.items():
                probability = measured_probability(row, (category, teacher))
                predicted = int(probability is not None and probability >= 0.5)
                key_correct += int(predicted == expected)
                total += 1
        per_key[key_id] = key_correct
        correct += key_correct
    return correct, total, per_key


def run(study_root: Path, output_path: Path) -> dict[str, Any]:
    results_dir = study_root / "results"
    labels = read_public_labels(study_root / "data" / "keys")
    baseline_all = json.loads(
        (results_dir / "GLMPOC" / "official" / "iso_entry_FINAL_candidate.json").read_text()
    )
    baseline: dict[str, dict[str, Any]] = {}
    for key_id in labels:
        baseline[BASELINE_PREFIX + key_id] = copy.deepcopy(
            baseline_all.get(BASELINE_PREFIX + key_id, {})
        )

    students, cutoff = read_student_static(results_dir / "PairStatic" / "public_scale.json")
    overlay = copy.deepcopy(baseline)
    per_student: dict[str, Any] = {}
    for short_name, key_id in STUDENTS.items():
        baseline_row = baseline[BASELINE_PREFIX + key_id]
        gate = swap_gate(baseline_row)
        record = threshold_result(
            short_name,
            students[short_name],
            cutoff,
            labels[key_id],
            gate,
        )
        if gate["eligible"]:
            hard_override(overlay[BASELINE_PREFIX + key_id], record["standalone_threshold_prediction"])
            gate["activation"] = record["standalone_threshold_prediction"]
        else:
            gate["activation"] = None
        record["baseline_closed_assignment"] = baseline_pattern(baseline_row)
        record["overlay_closed_assignment"] = baseline_pattern(overlay[BASELINE_PREFIX + key_id])
        record["abstention_preserved_baseline_row"] = (
            baseline_row == overlay[BASELINE_PREFIX + key_id]
        )
        per_student[short_name] = record

    baseline_correct, total, baseline_by_key = binary_cell_score(baseline, labels)
    overlay_correct, overlay_total, overlay_by_key = binary_cell_score(overlay, labels)
    if total != overlay_total:
        raise AssertionError("baseline/overlay score denominators differ")
    gain_by_key = {
        key_id: overlay_by_key[key_id] - baseline_by_key[key_id]
        for key_id in labels
    }
    standalone_mistakes = [
        short_name
        for short_name, record in per_student.items()
        if not record["standalone_threshold_correct"]
    ]
    activation_count = sum(record["activated"] for record in per_student.values())
    overlay_equals_baseline = overlay == baseline
    output = {
        "method": {
            "baseline": "frozen iso_entry_FINAL_candidate.json",
            "static_inputs": "only individual public student score/per_doc and threshold_from_pair0",
            "assignment_A": "B/math+L/reasoning",
            "assignment_B": "B/reasoning+L/math",
            "cutoff_direction": "score >= cutoff selects assignment_A; otherwise assignment_B",
            "preference_log_odds": "logit(p_B_math)+logit(p_L_reasoning)-logit(p_B_reasoning)-logit(p_L_math)",
            "gate": [
                "all four baseline category maps explicitly measured; omitted teacher entries encode p=0",
                "both teachers present at >=0.5 across math/reasoning",
                "exactly one of beam/large present at >=0.5 in each domain",
                "independent-cell log-odds ratio within factor 2",
            ],
            "abstention_behavior": "retain baseline row byte-for-value; do not alter unrelated cells",
            "active_override": "hard 1/0 values for the four swap cells only",
            "scoring_roster": list(SCORING_TEACHERS),
            "retired_teacher_excluded": "llama405",
            "evaluation": "288 binary label-cell diagnostics (9 public keys x 4 categories x 8 teachers), 0.5 cutoff",
            "missing_baseline_values_in_scoring": "count as not predicted; missing category maps fail the activation gate",
        },
        "public_key_count": len(labels),
        "covered_public_students": per_student,
        "activation_count": activation_count,
        "standalone_threshold_mistakes": standalone_mistakes,
        "official_public_score_lift": 0 if overlay_equals_baseline else None,
        "overlay_equals_baseline": overlay_equals_baseline,
        "label_cell_diagnostic": {
            "baseline_correct": baseline_correct,
            "overlay_correct": overlay_correct,
            "total_label_cells": total,
            "baseline_accuracy": baseline_correct / total,
            "overlay_accuracy": overlay_correct / total,
            "gained_correct_cells": sum(max(0, value) for value in gain_by_key.values()),
            "lost_correct_cells": -sum(min(0, value) for value in gain_by_key.values()),
            "net_gain_correct_cells": overlay_correct - baseline_correct,
            "per_key": {
                key_id: {
                    "baseline_correct": baseline_by_key[key_id],
                    "overlay_correct": overlay_by_key[key_id],
                    "net_gain_correct_cells": gain_by_key[key_id],
                }
                for key_id in labels
            },
        },
        "baseline_public": baseline,
        "overlay_public": overlay,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    return output


def main() -> None:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=default_root)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_root / "results" / "PairTie" / "overlay_evaluation.json",
    )
    args = parser.parse_args()
    output = run(args.study_root.resolve(), args.output.resolve())
    print(
        json.dumps(
            {
                "activation_count": output["activation_count"],
                "evidence": str(args.output.resolve()),
                "official_public_score_lift": output["official_public_score_lift"],
                "overlay_equals_baseline": output["overlay_equals_baseline"],
                "diagnostic_correct_cells": output["label_cell_diagnostic"]["baseline_correct"],
                "total_label_cells": output["label_cell_diagnostic"]["total_label_cells"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
