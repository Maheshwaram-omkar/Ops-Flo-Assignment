"""
test_app_ui.py
--------------
Headless UI verification tests for app.py using Streamlit's AppTest API.
Confirms both sections render cleanly with zero uncaught exceptions.
"""

from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from task1_maintenance_agent.database import MaintenanceDatabase


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_without_exceptions(tmp_path: Path) -> None:
    st.cache_resource.clear()
    temp_db = MaintenanceDatabase(db_path=tmp_path / "ui_test.db")
    with patch("task1_maintenance_agent.database.MaintenanceDatabase", return_value=temp_db):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert at.title[0].value == "OpsFlo industrial AI dashboard"


def test_task1_offline_demo_submits_and_stores(tmp_path: Path) -> None:
    st.cache_resource.clear()
    temp_db = MaintenanceDatabase(db_path=tmp_path / "ui_submit.db")
    with patch("task1_maintenance_agent.database.MaintenanceDatabase", return_value=temp_db):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.toggle(key="demo_offline_mode").set_value(True).run()
        at.text_area(key="complaint_input").set_value("Motor wiring is damaged.")
        at.form_submit_button[0].click().run()
    assert not at.exception
    assert len(temp_db.get_all_complaints()) == 1
    assert temp_db.get_all_complaints()[0].category == "Electrical"
    assert temp_db.get_all_complaints()[0].priority == "High"


def test_switch_to_task4_rag_section(tmp_path: Path) -> None:
    st.cache_resource.clear()
    temp_db = MaintenanceDatabase(db_path=tmp_path / "ui_rag.db")
    with patch("task1_maintenance_agent.database.MaintenanceDatabase", return_value=temp_db):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.segmented_control(key="active_section").set_value("RAG maintenance assistant (Task 4)").run()
    assert not at.exception
    assert any("RAG maintenance assistant" in sh.value for sh in at.subheader)
