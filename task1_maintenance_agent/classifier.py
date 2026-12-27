"""
classifier.py
-------------
LLM-powered maintenance complaint classifier for Task 1.

Design highlights:
1. Primary engine: Google Gemini via LangChain (`ChatGoogleGenerativeAI`),
   reading GEMINI_API_KEY (or GOOGLE_API_KEY) from environment / `.env`.
2. Strict validation: Every LLM response is parsed as JSON and validated
   with Pydantic (`MaintenanceClassification`). Invalid categories, invalid
   priorities, or malformed JSON are explicitly rejected.
3. Optional baseline: `classify_with_rules()` provides a simple keyword-based
   baseline (explicitly opted into, never silently disguised as an LLM call)
   so reviewers can test SQLite and UI flows without an API key.
"""

import json
import os
from pathlib import Path
import re
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import ValidationError

from .models import ComplaintInput, MaintenanceClassification
from .prompt import SYSTEM_PROMPT, build_user_prompt


# Load environment variables from project root .env regardless of working directory
ENV_FILE_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_FILE_PATH)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class MaintenanceClassifierError(Exception):
    """Raised when the classifier cannot produce a valid classification."""


class MissingAPIKeyError(MaintenanceClassifierError):
    """Raised when no Gemini API key is configured in environment variables."""


def get_gemini_api_key() -> Optional[str]:
    """Read Gemini API key from supported environment variable names."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key and key.strip() and "your_gemini_api_key" not in key.lower():
        return key.strip()
    return None


def _build_gemini_llm(api_key: str, model_name: Optional[str] = None) -> Any:
    """Create a LangChain ChatGoogleGenerativeAI instance."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    selected_model = model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    kwargs: dict[str, Any] = {
        "model": selected_model,
        "google_api_key": api_key,
    }
    # Newer Gemini Flash-Lite models use fixed sampling defaults and warn if temperature is passed.
    if "flash-lite" not in selected_model.lower():
        kwargs["temperature"] = 0.0
    return ChatGoogleGenerativeAI(**kwargs)


def _extract_json_text(raw_text: str) -> str:
    """
    Remove optional markdown code fences (e.g., ```json ... ```) from LLM output
    and isolate the JSON object substring if surrounding prose appears.
    """
    text = raw_text.strip()

    # Strip ```json ... ``` or ``` ... ``` wrappers
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # If the response contains extra text around a JSON object, extract {...}
    if not text.startswith("{"):
        obj_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if obj_match:
            text = obj_match.group(0).strip()

    return text


def _normalize_llm_content(response: Any) -> str:
    """Extract plain text from a LangChain AIMessage or string response."""
    if isinstance(response, str):
        return response
    content = getattr(response, "content", response)
    if isinstance(content, list):
        # Some newer Gemini SDK responses return a list of content blocks
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def parse_and_validate_response(raw_response: str, original_complaint: str) -> MaintenanceClassification:
    """
    Parse raw LLM text as JSON and strictly validate it with Pydantic.

    Raises:
        MaintenanceClassifierError: If JSON is malformed or schema validation fails.
    """
    if not raw_response or not raw_response.strip():
        raise MaintenanceClassifierError("LLM returned an empty response.")

    json_text = _extract_json_text(raw_response)

    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise MaintenanceClassifierError(
            f"LLM response is not valid JSON: {exc}. Raw response: {raw_response[:200]!r}"
        ) from exc

    if not isinstance(parsed, dict):
        raise MaintenanceClassifierError(
            f"Expected a JSON object from LLM, got {type(parsed).__name__}."
        )

    # Always preserve the user's exact original complaint text
    parsed["complaint"] = parsed.get("complaint") or original_complaint
    # If the LLM slightly rephrased the complaint, keep the original for database fidelity
    if str(parsed["complaint"]).strip() != original_complaint.strip():
        parsed["complaint"] = original_complaint.strip()

    try:
        return MaintenanceClassification.model_validate(parsed)
    except ValidationError as exc:
        raise MaintenanceClassifierError(
            f"LLM response failed schema validation: {exc}"
        ) from exc


def classify_complaint(
    complaint: str,
    llm: Optional[Any] = None,
    model_name: Optional[str] = None,
) -> MaintenanceClassification:
    """
    Validate user input, classify it using the LLM, and validate the output JSON.

    Args:
        complaint: Natural-language maintenance complaint text.
        llm: Optional pre-built LangChain LLM (useful for unit testing with mocks).
        model_name: Optional Gemini model name override.

    Returns:
        Validated MaintenanceClassification Pydantic object.

    Raises:
        ValueError: If user input is empty or invalid.
        MissingAPIKeyError: If no GEMINI_API_KEY / GOOGLE_API_KEY is configured.
        MaintenanceClassifierError: If LLM invocation or response validation fails.
    """
    validated_input = ComplaintInput(complaint=complaint)

    if llm is None:
        api_key = get_gemini_api_key()
        if not api_key:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not configured. "
                "Get a free API key from https://aistudio.google.com/, "
                "add GEMINI_API_KEY=your_key to your .env file, and restart the app."
            )
        llm = _build_gemini_llm(api_key=api_key, model_name=model_name)

    from langchain_core.messages import HumanMessage, SystemMessage

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_user_prompt(validated_input.complaint)),
    ]

    try:
        response = llm.invoke(messages)
    except Exception as exc:
        raise MaintenanceClassifierError(f"LLM API request failed: {exc}") from exc

    raw_text = _normalize_llm_content(response)
    return parse_and_validate_response(raw_text, validated_input.complaint)


def classify_with_rules(complaint: str) -> MaintenanceClassification:
    """
    Transparent keyword-based baseline classifier (for offline demos/comparison).

    This is NOT used silently when an API key is missing — callers must opt in
    explicitly so users always know whether Gemini LLM or rule-based logic ran.
    """
    validated_input = ComplaintInput(complaint=complaint)
    text = validated_input.complaint.lower()

    # Determine category via prioritized keyword groups
    sensor_keywords = ("sensor", "thermocouple", "rtd", "probe", "transducer", "reading", "calibration", "proximity")
    electrical_keywords = ("wiring", "wire", "electrical", "voltage", "circuit", "breaker", "fuse", "spark", "short", "burning smell", "power", "relay", "panel", "cable", "arc")
    mechanical_keywords = ("conveyor", "belt", "bearing", "roller", "pulley", "gear", "gearbox", "shaft", "coupling", "chain", "vibration", "vibrating", "noise", "grind", "squeal", "leak", "bolt")

    if any(kw in text for kw in sensor_keywords):
        category = "Sensor"
    elif any(kw in text for kw in electrical_keywords):
        category = "Electrical"
    elif any(kw in text for kw in mechanical_keywords):
        category = "Mechanical"
    elif "overheating" in text or "motor" in text:
        # Motor overheating is commonly an electrical/thermal overload fault
        category = "Electrical"
    else:
        category = "Unknown"

    # Determine priority based on safety risk, downtime, impact, and severity
    high_keywords = (
        "stopped", "stop", "halt", "down", "shutdown", "overheat", "overheating",
        "burning", "smoke", "fire", "spark", "arc", "shock", "hazard",
        "damaged wiring", "wiring is damaged", "exposed wire", "emergency", "critical",
    )
    low_keywords = (
        "minor", "slight", "small", "cosmetic", "paint", "clean", "dust",
        "routine", "scheduled", "lubricat", "slowly", "low priority",
    )

    if any(kw in text for kw in high_keywords):
        priority = "High"
        reason = "Rule-based baseline detected safety hazard, overheating, or equipment downtime indicator."
        action = "Stop and isolate the equipment using LOTO immediately, then dispatch a priority technician."
    elif any(kw in text for kw in low_keywords):
        priority = "Low"
        reason = "Rule-based baseline detected a minor or routine non-critical maintenance indicator."
        action = "Schedule inspection and servicing during the next planned maintenance window."
    else:
        priority = "Medium"
        if category == "Unknown":
            reason = "Complaint lacks specific subsystem keywords; flagged as Unknown for technician triage."
            action = "Assign a maintenance technician to inspect the machine and gather more fault details."
        else:
            reason = f"Rule-based baseline matched {category.lower()} issue without immediate shutdown/hazard keywords."
            action = f"Schedule a prompt {category.lower()} inspection to prevent escalation or unplanned downtime."

    return MaintenanceClassification(
        complaint=validated_input.complaint,
        category=category,  # type: ignore[arg-type]
        priority=priority,  # type: ignore[arg-type]
        reason=reason,
        recommended_action=action,
    )
