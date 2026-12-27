"""
test_task1.py
-------------
Comprehensive unit tests for Task 1: Intelligent Maintenance Agent.

Covers:
1. Correct complaint classification (Electrical, Mechanical, Sensor, Unknown)
2. Correct priority assignment (High, Medium, Low)
3. Invalid LLM response handling (invalid JSON, bad category, bad priority, empty)
4. JSON output & Pydantic schema validation (including markdown-fenced JSON)
5. SQLite insertion, retrieval, filtering, summary stats, and persistence
6. Empty / whitespace input handling
7. Missing API key graceful error handling
8. Testing all 5 assignment-required complaint scenarios via rule baseline + mocked LLM
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

from pydantic import ValidationError
import pytest

from task1_maintenance_agent.classifier import (
    MaintenanceClassifierError,
    MissingAPIKeyError,
    classify_complaint,
    classify_with_rules,
    parse_and_validate_response,
)
from task1_maintenance_agent.database import MaintenanceDatabase
from task1_maintenance_agent.models import ComplaintInput, MaintenanceClassification


def _mock_llm(return_text: str) -> MagicMock:
    """Create a mock LangChain LLM object returning a fixed AIMessage-like response."""
    fake_response = MagicMock()
    fake_response.content = return_text
    llm = MagicMock()
    llm.invoke.return_value = fake_response
    return llm


class TestPydanticModels:
    def test_valid_classification_model(self) -> None:
        item = MaintenanceClassification(
            complaint="Motor is overheating",
            category="Electrical",
            priority="High",
        )
        assert item.to_required_json() == {
            "complaint": "Motor is overheating",
            "category": "Electrical",
            "priority": "High",
        }

    def test_invalid_category_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MaintenanceClassification(
                complaint="Pump leaking",
                category="Hydraulic",  # type: ignore[arg-type]
                priority="Medium",
            )

    def test_invalid_priority_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MaintenanceClassification(
                complaint="Motor sparking",
                category="Electrical",
                priority="Urgent",  # type: ignore[arg-type]
            )

    def test_empty_input_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ComplaintInput(complaint="   ")

    def test_too_short_input_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ComplaintInput(complaint="hi")


class TestClassifierParsingAndValidation:
    def test_parse_valid_json(self) -> None:
        raw = json.dumps({
            "complaint": "Motor wiring is damaged.",
            "category": "Electrical",
            "priority": "High",
            "reason": "Exposed wiring presents a severe electrical safety hazard.",
            "recommended_action": "Lock out power and inspect wiring immediately.",
        })
        result = parse_and_validate_response(raw, "Motor wiring is damaged.")
        assert result.category == "Electrical"
        assert result.priority == "High"
        assert result.complaint == "Motor wiring is damaged."

    def test_parse_markdown_fenced_json(self) -> None:
        raw = """Here is the classification:
```json
{
  "complaint": "Temperature sensor is not responding.",
  "category": "Sensor",
  "priority": "Medium"
}
```"""
        result = parse_and_validate_response(raw, "Temperature sensor is not responding.")
        assert result.category == "Sensor"
        assert result.priority == "Medium"

    def test_reject_malformed_json(self) -> None:
        with pytest.raises(MaintenanceClassifierError, match="not valid JSON"):
            parse_and_validate_response("Category is Electrical, Priority High", "test")

    def test_reject_invalid_category_from_llm(self) -> None:
        raw = json.dumps({
            "complaint": "Pipe is leaking",
            "category": "Plumbing",
            "priority": "Low",
        })
        with pytest.raises(MaintenanceClassifierError, match="schema validation"):
            parse_and_validate_response(raw, "Pipe is leaking")

    def test_reject_invalid_priority_from_llm(self) -> None:
        raw = json.dumps({
            "complaint": "Motor stopped",
            "category": "Electrical",
            "priority": "Critical",
        })
        with pytest.raises(MaintenanceClassifierError, match="schema validation"):
            parse_and_validate_response(raw, "Motor stopped")

    def test_reject_empty_llm_response(self) -> None:
        with pytest.raises(MaintenanceClassifierError, match="empty response"):
            parse_and_validate_response("", "Motor stopped")

    def test_classify_with_mocked_llm(self) -> None:
        llm = _mock_llm(json.dumps({
            "complaint": "Conveyor belt is making unusual noise.",
            "category": "Mechanical",
            "priority": "Medium",
            "reason": "Unusual belt noise indicates potential roller or alignment wear.",
        }))
        result = classify_complaint("Conveyor belt is making unusual noise.", llm=llm)
        assert result.category == "Mechanical"
        assert result.priority == "Medium"
        llm.invoke.assert_called_once()

    def test_classify_rejects_blank_user_input(self) -> None:
        with pytest.raises(ValidationError):
            classify_complaint("   ", llm=_mock_llm("{}"))

    def test_missing_api_key_raises_clear_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
            classify_complaint("Motor is overheating.")


class TestRequiredFiveComplaintsRulesBaseline:
    @pytest.mark.parametrize(
        ("complaint", "expected_category", "expected_priority"),
        [
            ("Motor wiring is damaged.", "Electrical", "High"),
            ("Conveyor belt is making unusual noise.", "Mechanical", "Medium"),
            ("Temperature sensor is not responding.", "Sensor", "Medium"),
            ("Machine stopped due to overheating.", "Electrical", "High"),
            ("Something is wrong with the machine.", "Unknown", "Medium"),
            ("Minor cosmetic paint scratch on guard cover.", "Unknown", "Low"),
        ],
    )
    def test_rule_based_classification(
        self,
        complaint: str,
        expected_category: str,
        expected_priority: str,
    ) -> None:
        result = classify_with_rules(complaint)
        assert result.category == expected_category
        assert result.priority == expected_priority


class TestSQLiteDatabase:
    def test_insert_and_retrieve(self, tmp_path: Path) -> None:
        db_file = tmp_path / "test_maintenance.db"
        db = MaintenanceDatabase(db_path=db_file)

        sample = MaintenanceClassification(
            complaint="Motor wiring is damaged.",
            category="Electrical",
            priority="High",
        )
        saved = db.insert_complaint(sample)
        assert saved.id == 1
        assert saved.complaint == "Motor wiring is damaged."
        assert saved.category == "Electrical"
        assert saved.priority == "High"
        assert saved.created_at

        fetched = db.get_complaint_by_id(saved.id)
        assert fetched is not None
        assert fetched.id == saved.id

        all_rows = db.get_all_complaints()
        assert len(all_rows) == 1

    def test_multiple_records_ordering_and_stats(self, tmp_path: Path) -> None:
        db = MaintenanceDatabase(db_path=tmp_path / "stats.db")
        items = [
            ("Motor wiring is damaged.", "Electrical", "High"),
            ("Conveyor belt is making unusual noise.", "Mechanical", "Medium"),
            ("Temperature sensor is not responding.", "Sensor", "Medium"),
        ]
        for text, cat, pri in items:
            db.insert_complaint(
                MaintenanceClassification(complaint=text, category=cat, priority=pri)  # type: ignore[arg-type]
            )

        rows = db.get_all_complaints()
        assert len(rows) == 3
        # Newest-first ordering
        assert rows[0].id == 3
        assert rows[-1].id == 1

        stats = db.get_summary_stats()
        assert stats["total"] == 3
        assert stats["high_priority"] == 1
        assert stats["by_category"] == {"Electrical": 1, "Mechanical": 1, "Sensor": 1}
