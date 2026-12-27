"""
database.py
-----------
SQLite database layer for Task 1: Intelligent Maintenance Agent.

Why SQLite?
- Built directly into Python's standard library (`sqlite3`) — zero server setup.
- Perfect for local prototypes, single-node deployments, and technical demos.
- Supports ACID transactions, constraints, and standard SQL queries.

Table schema (`maintenance_complaints`):
    - id          INTEGER PRIMARY KEY AUTOINCREMENT
    - complaint   TEXT NOT NULL
    - category    TEXT NOT NULL (Electrical | Mechanical | Sensor | Unknown)
    - priority    TEXT NOT NULL (Low | Medium | High)
    - created_at  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
"""

from pathlib import Path
import sqlite3
from typing import Optional

from .models import ComplaintRecord, MaintenanceClassification


# Default database path inside the project root: database/maintenance.db
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "database" / "maintenance.db"


class MaintenanceDatabase:
    """Manages SQLite connections, schema setup, inserts, and queries."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        # Ensure parent folder (e.g., database/) exists before opening the DB file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        """Create and return a configured SQLite connection."""
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            # Row factory lets us access columns by name (e.g., row["category"])
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to connect to SQLite database at {self.db_path}: {exc}") from exc

    def init_db(self) -> None:
        """Create the maintenance_complaints table if it does not already exist."""
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS maintenance_complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint TEXT NOT NULL,
            category TEXT NOT NULL CHECK (
                category IN ('Electrical', 'Mechanical', 'Sensor', 'Unknown')
            ),
            priority TEXT NOT NULL CHECK (
                priority IN ('Low', 'Medium', 'High')
            ),
            created_at DATETIME NOT NULL DEFAULT (datetime('now', 'localtime'))
        );
        """
        conn = self.get_connection()
        try:
            with conn:  # Automatically commits on success or rolls back on error
                conn.execute(create_table_sql)
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to initialize database schema: {exc}") from exc
        finally:
            conn.close()

    def insert_complaint(self, result: MaintenanceClassification) -> ComplaintRecord:
        """
        Insert a validated MaintenanceClassification inside a transaction
        and return the newly saved ComplaintRecord (including id and timestamp).
        """
        insert_sql = """
        INSERT INTO maintenance_complaints (complaint, category, priority)
        VALUES (?, ?, ?);
        """
        select_sql = """
        SELECT id, complaint, category, priority, created_at
        FROM maintenance_complaints
        WHERE id = ?;
        """
        conn = self.get_connection()
        try:
            with conn:
                cursor = conn.execute(
                    insert_sql,
                    (result.complaint, result.category, result.priority),
                )
                new_id = cursor.lastrowid
                row = conn.execute(select_sql, (new_id,)).fetchone()

            if row is None:
                raise RuntimeError("Complaint was inserted but could not be retrieved.")

            return ComplaintRecord(
                id=row["id"],
                complaint=row["complaint"],
                category=row["category"],
                priority=row["priority"],
                created_at=str(row["created_at"]),
            )
        except sqlite3.Error as exc:
            # Explicit rollback safety in case error occurred outside context commit
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise RuntimeError(f"Database insert failed: {exc}") from exc
        finally:
            conn.close()

    def get_all_complaints(self, limit: Optional[int] = None) -> list[ComplaintRecord]:
        """Retrieve complaints ordered newest-first."""
        base_sql = """
        SELECT id, complaint, category, priority, created_at
        FROM maintenance_complaints
        ORDER BY id DESC
        """
        params: tuple[object, ...] = ()
        if limit is not None:
            if limit <= 0:
                return []
            base_sql += " LIMIT ?"
            params = (limit,)

        conn = self.get_connection()
        try:
            rows = conn.execute(base_sql, params).fetchall()
            return [
                ComplaintRecord(
                    id=row["id"],
                    complaint=row["complaint"],
                    category=row["category"],
                    priority=row["priority"],
                    created_at=str(row["created_at"]),
                )
                for row in rows
            ]
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to retrieve complaints: {exc}") from exc
        finally:
            conn.close()

    def get_complaint_by_id(self, record_id: int) -> Optional[ComplaintRecord]:
        """Fetch a single complaint record by its primary key ID."""
        sql = """
        SELECT id, complaint, category, priority, created_at
        FROM maintenance_complaints
        WHERE id = ?;
        """
        conn = self.get_connection()
        try:
            row = conn.execute(sql, (record_id,)).fetchone()
            if row is None:
                return None
            return ComplaintRecord(
                id=row["id"],
                complaint=row["complaint"],
                category=row["category"],
                priority=row["priority"],
                created_at=str(row["created_at"]),
            )
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to retrieve complaint id={record_id}: {exc}") from exc
        finally:
            conn.close()

    def get_summary_stats(self) -> dict[str, object]:
        """Return aggregate counts useful for dashboard KPIs."""
        conn = self.get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) AS cnt FROM maintenance_complaints;").fetchone()["cnt"]
            high_priority = conn.execute(
                "SELECT COUNT(*) AS cnt FROM maintenance_complaints WHERE priority = 'High';"
            ).fetchone()["cnt"]
            cat_rows = conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM maintenance_complaints GROUP BY category;"
            ).fetchall()
            pri_rows = conn.execute(
                "SELECT priority, COUNT(*) AS cnt FROM maintenance_complaints GROUP BY priority;"
            ).fetchall()

            return {
                "total": int(total),
                "high_priority": int(high_priority),
                "by_category": {row["category"]: int(row["cnt"]) for row in cat_rows},
                "by_priority": {row["priority"]: int(row["cnt"]) for row in pri_rows},
            }
        except sqlite3.Error as exc:
            raise RuntimeError(f"Failed to compute summary statistics: {exc}") from exc
        finally:
            conn.close()
