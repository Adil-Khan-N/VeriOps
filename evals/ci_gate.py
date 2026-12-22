"""Regression gate for VeriOps evaluation results."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Minimum acceptable evaluation metrics.
THRESHOLDS = {
    "recall_at_5": (0.85, "min"),
    "mrr": (0.85, "min"),
    "keyword_hit_rate": (0.80, "min"),
    "abstention_accuracy": (0.90, "min"),
    "citation_validity": (0.90, "min"),
    "false_abstention_rate": (0.15, "max"),
}

REQUIRED_FIELDS = {
    "case_id",
    "category",
    "should_abstain",
    "abstained",
    "recall_at_k",
    "reciprocal_rank",
    "keyword_hit_rate",
    "citation_valid",
    "latency_ms",
    "total_tokens",
}

def load_results(path: Path) -> list[dict[str, Any]]:
    """Load and validate evaluation results from JSON."""

    try:
        with path.open("r", encoding="utf-8") as file:
            results = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load results: {exc}") from exc

    if not isinstance(results, list) or not results:
        raise ValueError("Results must be a non-empty JSON list.")

    for index, case in enumerate(results):
        if not isinstance(case, dict):
            raise TypeError(f"Case {index} must be a JSON object.")

        missing = REQUIRED_FIELDS - case.keys()
        if missing:
            raise ValueError(
                f"Case {index} is missing fields: {sorted(missing)}"
            )

        for field in ("should_abstain", "abstained", "citation_valid"):
            if not isinstance(case[field], bool):
                raise TypeError(
                    f"Case {index}: {field} must be a boolean."
                )

        for field in ("latency_ms", "total_tokens"):
            value = case[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Case {index}: {field} must be a finite number."
                )

        for field in (
            "recall_at_k",
            "reciprocal_rank",
            "keyword_hit_rate",
        ):
            value = case[field]
            if value is None and case["should_abstain"]:
                continue

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Case {index}: {field} must be a finite number."
                )

            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"Case {index}: {field} must be between 0 and 1."
                )

    return results



def safe_mean(values: list[float]) -> float | None:
    """Calculate a mean, returning None for an empty split."""

    if not values:
        return None

    return sum(values) / len(values)


def compute_metrics(
    results: list[dict[str, Any]],
) -> dict[str, float | None]:
    """Compute evaluation metrics over answerable and all cases."""

    answerable = [
        case for case in results
        if not case["should_abstain"]
    ]

    return {
        # Answerable cases only.
        "recall_at_5": safe_mean(
            [case["recall_at_k"] for case in answerable]
        ),
        "mrr": safe_mean(
            [case["reciprocal_rank"] for case in answerable]
        ),
        "keyword_hit_rate": safe_mean(
            [case["keyword_hit_rate"] for case in answerable]
        ),
        "false_abstention_rate": safe_mean(
            [float(case["abstained"]) for case in answerable]
        ),

        # All cases.
        "abstention_accuracy": safe_mean(
            [
                float(case["abstained"] == case["should_abstain"])
                for case in results
            ]
        ),
        "citation_validity": safe_mean(
            [float(case["citation_valid"]) for case in results]
        ),
    }


def check_thresholds(
    metrics: dict[str, float | None],
) -> dict[str, bool]:
    """Check every metric against its configured threshold."""

    status = {}

    for name, (threshold, direction) in THRESHOLDS.items():
        value = metrics[name]

        if value is None:
            status[name] = False
        elif direction == "min":
            status[name] = value >= threshold
        else:
            status[name] = value <= threshold

    return status


def print_report(
    metrics: dict[str, float | None],
    status: dict[str, bool],
) -> None:
    """Print a concise CI evaluation report."""

    print("\n========== VERIOPS EVAL REGRESSION GATE ==========")
    print(
        f"{'Metric':<25} {'Actual':>10} "
        f"{'Threshold':>12} {'Status':>10}"
    )
    print("-" * 62)

    for name, (threshold, direction) in THRESHOLDS.items():
        value = metrics[name]

        actual = "N/A" if value is None else f"{value:.4f}"
        operator = ">=" if direction == "min" else "<="
        target = f"{operator} {threshold:.2f}"

        result = "PASS" if status[name] else "FAIL"

        print(
            f"{name:<25} {actual:>10} "
            f"{target:>12} {result:>10}"
        )

    print("-" * 62)

    if all(status.values()):
        print("RESULT: PASS - All regression checks passed.")
    else:
        failed = [
            name for name, passed in status.items()
            if not passed
        ]
        print(f"RESULT: FAIL - Regressed metrics: {', '.join(failed)}")


def main() -> int:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description="Run the VeriOps evaluation regression gate."
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=Path("docs/v1_results.json"),
        help="Path to evaluation results JSON.",
    )

    args = parser.parse_args()

    try:
        results = load_results(args.results)
        metrics = compute_metrics(results)
        status = check_thresholds(metrics)
        print_report(metrics, status)

        return 0 if all(status.values()) else 1

    except (ValueError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())