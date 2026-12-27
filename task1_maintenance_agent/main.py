"""
main.py
-------
Standalone CLI entry point for Task 1: Intelligent Maintenance Agent.

Usage examples (run from opsflo-ai-assignment/):
    python -m task1_maintenance_agent.main
    python -m task1_maintenance_agent.main --complaint "Motor wiring is damaged."
    python -m task1_maintenance_agent.main --complaint "Motor wiring is damaged." --demo-rules
    python -m task1_maintenance_agent.main --list
"""

import argparse
import json
import sys

from .classifier import (
    MaintenanceClassifierError,
    MissingAPIKeyError,
    classify_complaint,
    classify_with_rules,
)
from .database import MaintenanceDatabase


def process_complaint(
    complaint: str,
    db: MaintenanceDatabase,
    use_rules_baseline: bool = False,
) -> dict[str, object]:
    """Classify a single complaint, store it in SQLite, and return structured output."""
    if use_rules_baseline:
        classification = classify_with_rules(complaint)
        mode = "rule_based_baseline"
    else:
        classification = classify_complaint(complaint)
        mode = "gemini_llm"

    record = db.insert_complaint(classification)

    return {
        "result": classification.to_required_json(),
        "details": classification.to_full_dict(),
        "mode": mode,
        "database_record": record.model_dump(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OpsFlo Task 1 - Intelligent Maintenance Agent (CLI)"
    )
    parser.add_argument(
        "--complaint",
        type=str,
        help="Maintenance complaint text to analyze and store.",
    )
    parser.add_argument(
        "--demo-rules",
        action="store_true",
        help="Explicitly use the offline rule-based baseline instead of Gemini LLM.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Display all saved complaints from database/maintenance.db.",
    )
    args = parser.parse_args()

    db = MaintenanceDatabase()

    if args.list:
        records = db.get_all_complaints()
        if not records:
            print("No maintenance complaints stored yet.")
            return 0
        print(f"Stored Complaints ({len(records)}):")
        print("-" * 70)
        for rec in records:
            print(f"[ID {rec.id}] ({rec.priority} | {rec.category}) {rec.complaint} — {rec.created_at}")
        return 0

    complaint_text = args.complaint
    if not complaint_text:
        complaint_text = input("Enter maintenance complaint: ").strip()

    try:
        output = process_complaint(
            complaint=complaint_text,
            db=db,
            use_rules_baseline=args.demo_rules,
        )
    except ValueError as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 1
    except MissingAPIKeyError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        print("Tip: Re-run with --demo-rules to test SQLite storage offline.", file=sys.stderr)
        return 1
    except MaintenanceClassifierError as exc:
        print(f"[CLASSIFIER ERROR] {exc}", file=sys.stderr)
        return 1

    print("\n=== Classification Result (Required JSON) ===")
    print(json.dumps(output["result"], indent=2))
    print("\n=== Full Details ===")
    print(json.dumps(output["details"], indent=2))
    rec = output["database_record"]
    print(f"\n[SAVED] Stored in {db.db_path} with ID={rec['id']} at {rec['created_at']} (mode={output['mode']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
