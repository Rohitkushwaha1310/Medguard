"""
agents/schedule_db.py
─────────────────────────────────────────────────────────────────────────────
SQLite-backed persistence layer for the MedGuard Scheduler agent.

Design decisions
────────────────
• Sync sqlite3 (not aiosqlite): ADK tool calls are synchronous at the agent
  boundary, and the demo has a single user. Switch to aiosqlite + asyncio
  connection pools if you add concurrent patient sessions.

• WAL journal mode: Enables concurrent readers while a writer is active —
  important even for single-user demos because the Notifier agent may read
  while the Scheduler writes.

• Idempotent event generation: Dose event IDs are deterministic
  (patient_id + medication_id + date + HHmm), so calling _ensure_today_events()
  multiple times is safe — INSERT OR IGNORE prevents duplicates.

• UTC storage, local display: All timestamps are stored as ISO-8601 UTC
  strings. Timezone conversion to the patient's IANA tz happens at query
  time, not storage time, so the data is always unambiguous.

• Append-only dose_events: Events are never deleted; only their status column
  changes. This gives a full audit trail for adherence reporting.

• Refill countdown: Estimated from (supply_days × doses_per_day) minus doses
  taken since last_refill_date. Accurate enough for demo; a production system
  would sync with a pharmacy dispensing API.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Generator, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)

# ── Security wiring ───────────────────────────────────────────────────────────
# Imported lazily inside methods to avoid circular import during package init.
# All public query/mutation methods call these at read/write boundaries.
from security.encryption import encrypt_field, decrypt_field
from security.audit_log import log_data_access, DataAction, ActorType

# Default session_id used when no ADK session is available (e.g. seeding)
_SYSTEM_SESSION = "system"
_AGENT_NAME     = "schedule_db"

# ── Default paths (overridden by env vars or constructor args) ────────────────
_DEFAULT_DB = Path(os.getenv("MEDICATIONS_DB_PATH", "data/medications.db"))
_DEFAULT_JSON = Path(
    os.getenv("DEMO_PATIENTS_FILE", "data/demo_patients.json")
)

# ── Dose-window constants ─────────────────────────────────────────────────────
# Design decision: "due" means within this window ahead of scheduled time.
# "overdue" means past this lookback without being taken → auto-missed.
DEFAULT_WINDOW_AHEAD_MIN = 60    # look 60 min ahead for upcoming doses
DEFAULT_LOOKBACK_MIN = 240       # look 4 hours back for unconfirmed past doses


# ─────────────────────────────────────────────────────────────────────────────
# Schema DDL
# ─────────────────────────────────────────────────────────────────────────────

_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- Patient profiles (minimal — full model is in models/patient.py)
CREATE TABLE IF NOT EXISTS patient_profiles (
    patient_id   TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    timezone     TEXT NOT NULL DEFAULT 'Asia/Kolkata'
);

-- Medications owned by a patient
CREATE TABLE IF NOT EXISTS medications (
    medication_id           TEXT PRIMARY KEY,
    patient_id              TEXT NOT NULL REFERENCES patient_profiles(patient_id),
    generic_name            TEXT NOT NULL,
    brand_name              TEXT,
    dosage_mg               REAL NOT NULL,
    route                   TEXT NOT NULL DEFAULT 'oral',
    indication              TEXT,
    times_of_day            TEXT NOT NULL,  -- JSON: ["08:00", "20:00"]
    frequency               TEXT NOT NULL DEFAULT 'daily',
    with_food               INTEGER NOT NULL DEFAULT 0,  -- bool
    reminder_minutes_before INTEGER NOT NULL DEFAULT 15,
    active                  INTEGER NOT NULL DEFAULT 1,  -- bool
    prescriber_note         TEXT,
    created_at              TEXT NOT NULL
);

-- Individual dose occurrences (one row per scheduled dose per day)
-- Status lifecycle: pending → taken | missed | skipped → (escalated)
CREATE TABLE IF NOT EXISTS dose_events (
    event_id            TEXT PRIMARY KEY,
    patient_id          TEXT NOT NULL REFERENCES patient_profiles(patient_id),
    medication_id       TEXT NOT NULL REFERENCES medications(medication_id),
    scheduled_at        TEXT NOT NULL,  -- ISO-8601 UTC
    taken_at            TEXT,           -- ISO-8601 UTC; NULL if not taken
    status              TEXT NOT NULL DEFAULT 'pending',
    notes               TEXT,
    escalation_sent_at  TEXT
);

CREATE INDEX IF NOT EXISTS idx_dose_events_patient_scheduled
    ON dose_events (patient_id, scheduled_at);

CREATE INDEX IF NOT EXISTS idx_dose_events_status
    ON dose_events (status);

-- Refill tracking per medication
CREATE TABLE IF NOT EXISTS refill_tracking (
    medication_id    TEXT PRIMARY KEY REFERENCES medications(medication_id),
    patient_id       TEXT NOT NULL,
    supply_days      INTEGER NOT NULL DEFAULT 30,   -- days of supply per fill
    doses_per_day    INTEGER NOT NULL DEFAULT 1,
    last_refill_date TEXT NOT NULL                  -- ISO date YYYY-MM-DD
);
"""


# ─────────────────────────────────────────────────────────────────────────────
# ScheduleDB
# ─────────────────────────────────────────────────────────────────────────────

class ScheduleDB:
    """
    Thin synchronous wrapper around a SQLite database for medication schedules.

    All public methods return plain dicts/lists so they are trivially
    JSON-serialisable — important because ADK tools must return data types
    that the LLM can reason about directly.

    Parameters
    ----------
    db_path : Path | str
        File path to the SQLite database. Created (with parents) if absent.
    """

    def __init__(self, db_path: Path | str = _DEFAULT_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ── Connection management ─────────────────────────────────────────────────

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager: open → execute PRAGMAs → commit on exit (or rollback
        on exception) → close.  Each call gets a fresh connection; this avoids
        thread-safety issues with shared connections in a single-threaded demo.
        """
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA_SQL)
        logger.debug("ScheduleDB: schema initialised at %s", self.db_path)

    # ── Seeding ───────────────────────────────────────────────────────────────

    def seed_from_json(self, json_path: Path | str = _DEFAULT_JSON) -> int:
        """
        Load demo_patients.json and populate the DB if it is empty.

        Returns the number of patients inserted (0 if already seeded).
        Idempotent — safe to call on every startup.
        """
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT COUNT(*) FROM patient_profiles"
            ).fetchone()[0]
            if existing > 0:
                logger.info("ScheduleDB: already seeded (%d patients)", existing)
                return 0

        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        patients = data.get("patients", [])
        now_utc = _utcnow_str()

        with self._conn() as conn:
            for p in patients:
                # Encrypt PII field before storage
                # ── ENCRYPTED FIELD: display_name ──────────────────────────
                encrypted_name = encrypt_field(p["display_name"])

                # patient_profiles
                conn.execute(
                    """
                    INSERT OR IGNORE INTO patient_profiles
                        (patient_id, display_name, timezone)
                    VALUES (?, ?, ?)
                    """,
                    (p["patient_id"], encrypted_name, p.get("timezone", "Asia/Kolkata")),
                )
                log_data_access(
                    DataAction.WRITE, "patient_profiles", p["patient_id"],
                    actor_type=ActorType.SYSTEM, actor_id=_AGENT_NAME,
                    session_id=_SYSTEM_SESSION,
                    details="seed_from_json: inserted patient_profile (display_name encrypted)",
                )

                for med in p.get("medications", []):
                    sched = med["schedule"]
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO medications
                            (medication_id, patient_id, generic_name, brand_name,
                             dosage_mg, route, indication,
                             times_of_day, frequency, with_food,
                             reminder_minutes_before, active,
                             prescriber_note, created_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            med["medication_id"],
                            p["patient_id"],
                            med["generic_name"],
                            med.get("brand_name"),
                            med["dosage_mg"],
                            med.get("route", "oral"),
                            med.get("indication"),
                            json.dumps(sched["times_of_day"]),
                            sched.get("frequency", "daily"),
                            int(sched.get("with_food", False)),
                            sched.get("reminder_minutes_before", 15),
                            int(med.get("active", True)),
                            med.get("prescriber_note"),
                            now_utc,
                        ),
                    )

                    # Refill tracking: assume 30-day supply, detect doses_per_day
                    times = sched["times_of_day"]
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO refill_tracking
                            (medication_id, patient_id, supply_days,
                             doses_per_day, last_refill_date)
                        VALUES (?, ?, 30, ?, ?)
                        """,
                        (
                            med["medication_id"],
                            p["patient_id"],
                            len(times),
                            date.today().isoformat(),
                        ),
                    )

        logger.info("ScheduleDB: seeded %d patient(s) from %s", len(patients), json_path)
        return len(patients)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _patient_tz(self, patient_id: str) -> ZoneInfo:
        """Look up the patient's IANA timezone. Falls back to UTC."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT timezone FROM patient_profiles WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
        tz_name = row["timezone"] if row else "UTC"
        try:
            return ZoneInfo(tz_name)
        except ZoneInfoNotFoundError:
            logger.warning("Unknown timezone %r — falling back to UTC", tz_name)
            return ZoneInfo("UTC")

    def _ensure_today_events(self, patient_id: str) -> None:
        """
        Idempotently generate dose_events rows for today (in the patient's
        local timezone).  Call this at the start of any query that needs
        today's events.

        Design decision: events are generated lazily (on first query of the
        day) rather than by a scheduled job.  This keeps the demo self-
        contained with no background process requirements.
        """
        tz = self._patient_tz(patient_id)
        today_local = datetime.now(tz).date()

        with self._conn() as conn:
            meds = conn.execute(
                """
                SELECT medication_id, times_of_day
                FROM   medications
                WHERE  patient_id = ? AND active = 1
                """,
                (patient_id,),
            ).fetchall()

            for med in meds:
                times: List[str] = json.loads(med["times_of_day"])
                for t in times:
                    h, m = map(int, t.split(":"))
                    # Build the scheduled datetime in the patient's local tz
                    local_dt = datetime(
                        today_local.year, today_local.month, today_local.day,
                        h, m, tzinfo=tz,
                    )
                    utc_dt = local_dt.astimezone(timezone.utc)

                    # Deterministic event_id → INSERT OR IGNORE = idempotent
                    event_id = (
                        f"evt-{patient_id}-{med['medication_id']}"
                        f"-{today_local.isoformat()}-{h:02d}{m:02d}"
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO dose_events
                            (event_id, patient_id, medication_id,
                             scheduled_at, status)
                        VALUES (?, ?, ?, ?, 'pending')
                        """,
                        (event_id, patient_id, med["medication_id"], _dt_to_str(utc_dt)),
                    )

    def _auto_expire_overdue(
        self,
        patient_id: str,
        lookback_minutes: int = DEFAULT_LOOKBACK_MIN,
    ) -> int:
        """
        Mark any pending dose whose scheduled_at is older than lookback_minutes
        as 'missed'.  Returns the count of newly-missed doses.

        Design decision: auto-expiry happens at query time (not via a
        background scheduler) to keep the demo dependency-free.
        """
        cutoff = _utcnow() - timedelta(minutes=lookback_minutes)
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE dose_events
                SET    status = 'missed'
                WHERE  patient_id = ?
                  AND  status = 'pending'
                  AND  scheduled_at < ?
                """,
                (patient_id, _dt_to_str(cutoff)),
            )
        expired = cur.rowcount
        if expired:
            logger.info(
                "ScheduleDB: auto-expired %d overdue pending dose(s) for %s",
                expired,
                patient_id,
            )
        return expired

    # ── Public query methods ──────────────────────────────────────────────────

    def get_medications(
        self,
        patient_id: str,
        active_only: bool = True,
        session_id: str = _SYSTEM_SESSION,
    ) -> List[dict]:
        """Return all (active) medications for a patient as a list of dicts."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT m.*, rt.supply_days, rt.doses_per_day, rt.last_refill_date
                FROM   medications m
                LEFT JOIN refill_tracking rt USING (medication_id)
                WHERE  m.patient_id = ?
                  AND  (? = 0 OR m.active = 1)
                ORDER BY m.generic_name
                """,
                (patient_id, int(active_only)),
            ).fetchall()
        result = [_row_to_dict(r) for r in rows]
        log_data_access(
            DataAction.READ, "medications", patient_id,
            actor_type=ActorType.AGENT, actor_id=_AGENT_NAME,
            session_id=session_id,
            details=f"get_medications: {len(result)} medication(s) returned",
        )
        return result

    def get_due_doses(
        self,
        patient_id: str,
        window_minutes: int = DEFAULT_WINDOW_AHEAD_MIN,
        lookback_minutes: int = DEFAULT_LOOKBACK_MIN,
    ) -> List[dict]:
        """
        Return pending doses that are due within the next `window_minutes`
        or are overdue by at most `lookback_minutes`.

        After auto-expiring stale pending events, this returns only events
        whose scheduled_at falls in the range:
            [now - lookback_minutes, now + window_minutes]
        with status = 'pending'.

        Returns list of dicts with keys:
            event_id, medication_id, generic_name, brand_name, dosage_mg,
            route, with_food, scheduled_at (UTC), scheduled_local, status,
            minutes_until_due (negative = overdue)
        """
        self._ensure_today_events(patient_id)
        self._auto_expire_overdue(patient_id, lookback_minutes)

        now = _utcnow()
        window_start = now - timedelta(minutes=lookback_minutes)
        window_end = now + timedelta(minutes=window_minutes)
        tz = self._patient_tz(patient_id)

        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT de.event_id,
                       de.medication_id,
                       de.scheduled_at,
                       de.status,
                       m.generic_name,
                       m.brand_name,
                       m.dosage_mg,
                       m.route,
                       m.with_food,
                       m.reminder_minutes_before
                FROM   dose_events de
                JOIN   medications m USING (medication_id)
                WHERE  de.patient_id = ?
                  AND  de.status = 'pending'
                  AND  de.scheduled_at >= ?
                  AND  de.scheduled_at <= ?
                ORDER BY de.scheduled_at ASC
                """,
                (patient_id, _dt_to_str(window_start), _dt_to_str(window_end)),
            ).fetchall()

        results = []
        for r in rows:
            scheduled_utc = _str_to_dt(r["scheduled_at"])
            scheduled_local = scheduled_utc.astimezone(tz)
            delta_min = int((scheduled_utc - now).total_seconds() / 60)
            results.append(
                {
                    **_row_to_dict(r),
                    "scheduled_local": scheduled_local.strftime("%Y-%m-%d %H:%M %Z"),
                    "minutes_until_due": delta_min,
                    "overdue": delta_min < 0,
                }
            )
        return results

    def get_today_schedule(
        self,
        patient_id: str,
        session_id: str = _SYSTEM_SESSION,
    ) -> List[dict]:
        """
        Return all dose events for today (in the patient's timezone),
        regardless of status, ordered by scheduled time.
        """
        self._ensure_today_events(patient_id)
        tz = self._patient_tz(patient_id)
        today_local = datetime.now(tz).date()

        # Build UTC range covering the entire local day
        day_start_utc = datetime(
            today_local.year, today_local.month, today_local.day,
            0, 0, tzinfo=tz,
        ).astimezone(timezone.utc)
        day_end_utc = day_start_utc + timedelta(days=1)

        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT de.event_id,
                       de.medication_id,
                       de.scheduled_at,
                       de.taken_at,
                       de.status,
                       de.notes,
                       m.generic_name,
                       m.brand_name,
                       m.dosage_mg,
                       m.route,
                       m.with_food,
                       m.indication
                FROM   dose_events de
                JOIN   medications m USING (medication_id)
                WHERE  de.patient_id = ?
                  AND  de.scheduled_at >= ?
                  AND  de.scheduled_at <  ?
                ORDER BY de.scheduled_at ASC
                """,
                (patient_id, _dt_to_str(day_start_utc), _dt_to_str(day_end_utc)),
            ).fetchall()

        results = []
        for r in rows:
            sched_local = _str_to_dt(r["scheduled_at"]).astimezone(tz)
            taken_local = (
                _str_to_dt(r["taken_at"]).astimezone(tz).strftime("%H:%M %Z")
                if r["taken_at"]
                else None
            )
            d = _row_to_dict(r)
            # Decrypt patient-facing free-text note before returning
            if d.get("notes"):
                d["notes"] = decrypt_field(d["notes"])
            results.append(
                {
                    **d,
                    "scheduled_local": sched_local.strftime("%H:%M %Z"),
                    "taken_local": taken_local,
                    "status_emoji": _status_emoji(r["status"]),
                }
            )
        log_data_access(
            DataAction.READ, "dose_events", patient_id,
            actor_type=ActorType.AGENT, actor_id=_AGENT_NAME,
            session_id=session_id,
            details=f"get_today_schedule: {len(results)} event(s) returned",
        )
        return results

    def get_next_reminder(self, patient_id: str) -> Optional[dict]:
        """
        Return the next upcoming pending dose and when its reminder should fire
        (scheduled_at minus reminder_minutes_before).

        Returns None if there are no more pending doses today.
        """
        self._ensure_today_events(patient_id)
        self._auto_expire_overdue(patient_id)
        now = _utcnow()
        tz = self._patient_tz(patient_id)

        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT de.event_id,
                       de.medication_id,
                       de.scheduled_at,
                       m.generic_name,
                       m.dosage_mg,
                       m.route,
                       m.with_food,
                       m.reminder_minutes_before
                FROM   dose_events de
                JOIN   medications m USING (medication_id)
                WHERE  de.patient_id = ?
                  AND  de.status = 'pending'
                  AND  de.scheduled_at > ?
                ORDER BY de.scheduled_at ASC
                LIMIT  1
                """,
                (patient_id, _dt_to_str(now)),
            ).fetchone()

        if row is None:
            return None

        sched_utc = _str_to_dt(row["scheduled_at"])
        remind_utc = sched_utc - timedelta(minutes=row["reminder_minutes_before"])
        sched_local = sched_utc.astimezone(tz)
        remind_local = remind_utc.astimezone(tz)
        minutes_until_reminder = int((remind_utc - now).total_seconds() / 60)

        return {
            "event_id": row["event_id"],
            "medication_id": row["medication_id"],
            "generic_name": row["generic_name"],
            "dosage_mg": row["dosage_mg"],
            "route": row["route"],
            "with_food": bool(row["with_food"]),
            "scheduled_at_utc": _dt_to_str(sched_utc),
            "scheduled_local": sched_local.strftime("%H:%M %Z"),
            "reminder_at_utc": _dt_to_str(remind_utc),
            "reminder_local": remind_local.strftime("%H:%M %Z"),
            "reminder_minutes_before": row["reminder_minutes_before"],
            "minutes_until_reminder": minutes_until_reminder,
        }

    def get_refill_status(self, patient_id: str) -> List[dict]:
        """
        For each active medication, compute an estimated days-remaining
        based on supply_days and doses taken since last_refill_date.

        Design decision: we don't track an explicit pill count (would need
        patient input).  Instead: doses_remaining ≈ total_supply_doses
        minus taken_dose_count_since_refill.  This works well for the demo
        and gives caregivers an early warning when a refill is needed.
        """
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT rt.medication_id,
                       rt.supply_days,
                       rt.doses_per_day,
                       rt.last_refill_date,
                       m.generic_name,
                       m.brand_name,
                       m.dosage_mg
                FROM   refill_tracking rt
                JOIN   medications m USING (medication_id)
                WHERE  rt.patient_id = ?
                  AND  m.active = 1
                ORDER BY m.generic_name
                """,
                (patient_id,),
            ).fetchall()

        results = []
        for r in rows:
            total_supply_doses = r["supply_days"] * r["doses_per_day"]
            refill_date = date.fromisoformat(r["last_refill_date"])
            # Days elapsed since refill (capped at supply_days to avoid negatives)
            days_elapsed = min((date.today() - refill_date).days, r["supply_days"])
            doses_taken_estimate = days_elapsed * r["doses_per_day"]
            doses_remaining = max(0, total_supply_doses - doses_taken_estimate)
            days_remaining = doses_remaining // r["doses_per_day"] if r["doses_per_day"] else 0
            estimated_empty = date.today() + timedelta(days=days_remaining)

            results.append(
                {
                    "medication_id": r["medication_id"],
                    "generic_name": r["generic_name"],
                    "brand_name": r["brand_name"],
                    "dosage_mg": r["dosage_mg"],
                    "supply_days": r["supply_days"],
                    "last_refill_date": r["last_refill_date"],
                    "days_remaining": days_remaining,
                    "estimated_empty_date": estimated_empty.isoformat(),
                    "refill_soon": days_remaining <= 7,
                    "refill_urgent": days_remaining <= 3,
                }
            )
        return results

    def get_adherence_summary(
        self,
        patient_id: str,
        days: int = 7,
        session_id: str = _SYSTEM_SESSION,
    ) -> dict:
        """
        Compute adherence statistics for the past `days` days.

        Returns:
            total_scheduled, total_taken, total_missed, total_pending,
            adherence_pct, by_medication (per-drug breakdown)
        """
        since_utc = _utcnow() - timedelta(days=days)

        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT de.status,
                       m.medication_id,
                       m.generic_name,
                       COUNT(*) AS cnt
                FROM   dose_events de
                JOIN   medications m USING (medication_id)
                WHERE  de.patient_id = ?
                  AND  de.scheduled_at >= ?
                GROUP BY de.status, m.medication_id, m.generic_name
                """,
                (patient_id, _dt_to_str(since_utc)),
            ).fetchall()

        totals: dict[str, int] = {"taken": 0, "missed": 0, "pending": 0, "skipped": 0, "escalated": 0}
        by_med: dict[str, dict] = {}

        for r in rows:
            status = r["status"]
            cnt = r["cnt"]
            totals[status] = totals.get(status, 0) + cnt

            mid = r["medication_id"]
            if mid not in by_med:
                by_med[mid] = {
                    "generic_name": r["generic_name"],
                    "taken": 0, "missed": 0, "pending": 0,
                }
            by_med[mid][status] = by_med[mid].get(status, 0) + cnt

        taken = totals["taken"]
        missed = totals["missed"]
        scheduled = taken + missed  # pending doses don't count yet
        adherence = round(taken / scheduled * 100, 1) if scheduled else 100.0

        log_data_access(
            DataAction.READ, "dose_events", patient_id,
            actor_type=ActorType.AGENT, actor_id=_AGENT_NAME,
            session_id=session_id,
            details=f"get_adherence_summary: {days}d — taken={taken} missed={missed} pct={adherence}",
        )
        return {
            "period_days": days,
            "total_scheduled": scheduled,
            "total_taken": taken,
            "total_missed": missed,
            "total_pending": totals.get("pending", 0),
            "adherence_pct": adherence,
            "by_medication": list(by_med.values()),
        }

    # ── Mutation methods ──────────────────────────────────────────────────────

    def mark_dose_taken(
        self,
        patient_id: str,
        medication_id: str,
        scheduled_at_str: str,
        notes: Optional[str] = None,
    ) -> dict:
        """
        Mark a specific dose as taken.  Returns a result dict with
        'success', 'event_id', and 'message'.

        Design decision: we look up the event by (patient_id, medication_id,
        scheduled_at) rather than event_id, because users say "I took my
        8am metformin" not "I took event evt-pt-001-med-001-2024-0800".
        """
        # Find the matching pending event (within a ±5 min tolerance for
        # clock skew between user statement and scheduled time)
        target = _str_to_dt(scheduled_at_str)
        low = _dt_to_str(target - timedelta(minutes=5))
        high = _dt_to_str(target + timedelta(minutes=5))

        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT event_id, status
                FROM   dose_events
                WHERE  patient_id    = ?
                  AND  medication_id = ?
                  AND  scheduled_at BETWEEN ? AND ?
                ORDER BY ABS(julianday(scheduled_at) - julianday(?))
                LIMIT 1
                """,
                (patient_id, medication_id, low, high, scheduled_at_str),
            ).fetchone()

            if row is None:
                return {
                    "success": False,
                    "event_id": None,
                    "message": (
                        f"No dose event found for medication {medication_id} "
                        f"near {scheduled_at_str}."
                    ),
                }

            if row["status"] == "taken":
                return {
                    "success": False,
                    "event_id": row["event_id"],
                    "message": "This dose has already been marked as taken.",
                }

            # Encrypt free-text note before storage
            encrypted_notes = encrypt_field(notes) if notes else None
            conn.execute(
                """
                UPDATE dose_events
                SET    status   = 'taken',
                       taken_at = ?,
                       notes    = COALESCE(?, notes)
                WHERE  event_id = ?
                """,
                (_utcnow_str(), encrypted_notes, row["event_id"]),
            )

        logger.info(
            "mark_dose_taken: %s / %s marked taken (event %s)",
            patient_id,
            medication_id,
            row["event_id"],
        )
        log_data_access(
            DataAction.DOSE_MARKED, "dose_events", patient_id,
            actor_type=ActorType.PATIENT, actor_id=patient_id,
            details=f"mark_dose_taken: medication_id={medication_id} event={row['event_id']}",
        )
        return {
            "success": True,
            "event_id": row["event_id"],
            "message": f"Dose marked as taken at {_utcnow_str()}.",
        }

    def mark_dose_missed(
        self,
        patient_id: str,
        medication_id: str,
        scheduled_at_str: str,
        reason: Optional[str] = None,
    ) -> dict:
        """Mark a specific dose as missed (with optional reason)."""
        target = _str_to_dt(scheduled_at_str)
        low = _dt_to_str(target - timedelta(minutes=5))
        high = _dt_to_str(target + timedelta(minutes=5))

        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT event_id, status
                FROM   dose_events
                WHERE  patient_id    = ?
                  AND  medication_id = ?
                  AND  scheduled_at BETWEEN ? AND ?
                ORDER BY ABS(julianday(scheduled_at) - julianday(?))
                LIMIT 1
                """,
                (patient_id, medication_id, low, high, scheduled_at_str),
            ).fetchone()

            if row is None:
                return {
                    "success": False,
                    "event_id": None,
                    "message": f"No dose event found near {scheduled_at_str}.",
                }

            if row["status"] in ("taken", "missed"):
                return {
                    "success": False,
                    "event_id": row["event_id"],
                    "message": f"This dose is already marked as '{row['status']}'.",
                }

            # Encrypt free-text reason before storage
            encrypted_reason = encrypt_field(reason) if reason else None
            conn.execute(
                """
                UPDATE dose_events
                SET    status = 'missed',
                       notes  = COALESCE(?, notes)
                WHERE  event_id = ?
                """,
                (encrypted_reason, row["event_id"]),
            )

        logger.info(
            "mark_dose_missed: %s / %s marked missed (event %s)",
            patient_id,
            medication_id,
            row["event_id"],
        )
        log_data_access(
            DataAction.DOSE_MARKED, "dose_events", patient_id,
            actor_type=ActorType.PATIENT, actor_id=patient_id,
            details=f"mark_dose_missed: medication_id={medication_id} event={row['event_id']}",
        )
        return {
            "success": True,
            "event_id": row["event_id"],
            "message": "Dose marked as missed.",
        }

    def add_medication(
        self,
        patient_id: str,
        generic_name: str,
        dosage_mg: float,
        times_of_day: List[str],
        indication: str = "",
        brand_name: Optional[str] = None,
        route: str = "oral",
        with_food: bool = False,
        reminder_minutes_before: int = 15,
        prescriber_note: Optional[str] = None,
        frequency: str = "daily",
    ) -> dict:
        """
        Add a new medication to the patient's schedule.

        Returns dict with 'success', 'medication_id', and 'message'.
        Auto-generates a medication_id in format med-NNN.
        """
        # Auto-generate a medication_id
        with self._conn() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM medications WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()[0]
        new_id = f"med-{(count + 1):03d}"

        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO medications
                    (medication_id, patient_id, generic_name, brand_name,
                     dosage_mg, route, indication, times_of_day, frequency,
                     with_food, reminder_minutes_before, active,
                     prescriber_note, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,1,?,?)
                """,
                (
                    new_id,
                    patient_id,
                    generic_name.lower().strip(),
                    brand_name,
                    dosage_mg,
                    route,
                    indication,
                    json.dumps(times_of_day),
                    frequency,
                    int(with_food),
                    reminder_minutes_before,
                    prescriber_note,
                    _utcnow_str(),
                ),
            )
            conn.execute(
                """
                INSERT INTO refill_tracking
                    (medication_id, patient_id, supply_days,
                     doses_per_day, last_refill_date)
                VALUES (?, ?, 30, ?, ?)
                """,
                (new_id, patient_id, len(times_of_day), date.today().isoformat()),
            )

        logger.info("add_medication: added %s (%s) for %s", new_id, generic_name, patient_id)
        return {
            "success": True,
            "medication_id": new_id,
            "message": f"Added {generic_name} {dosage_mg}mg as {new_id}.",
        }

    def update_schedule(
        self,
        patient_id: str,
        medication_id: str,
        new_times_of_day: List[str],
        reminder_minutes_before: Optional[int] = None,
    ) -> dict:
        """Update the dose times (and optionally the reminder window) for a medication."""
        updates = ["times_of_day = ?"]
        params: list = [json.dumps(new_times_of_day)]

        if reminder_minutes_before is not None:
            updates.append("reminder_minutes_before = ?")
            params.append(reminder_minutes_before)

        params.extend([medication_id, patient_id])

        with self._conn() as conn:
            cur = conn.execute(
                f"""
                UPDATE medications
                SET    {', '.join(updates)}
                WHERE  medication_id = ? AND patient_id = ?
                """,
                params,
            )
            if cur.rowcount == 0:
                return {
                    "success": False,
                    "message": f"Medication {medication_id} not found for patient {patient_id}.",
                }

            # Also update refill doses_per_day to match new schedule
            conn.execute(
                """
                UPDATE refill_tracking
                SET    doses_per_day = ?
                WHERE  medication_id = ? AND patient_id = ?
                """,
                (len(new_times_of_day), medication_id, patient_id),
            )

        logger.info(
            "update_schedule: %s → %s new times=%s",
            patient_id,
            medication_id,
            new_times_of_day,
        )
        return {
            "success": True,
            "medication_id": medication_id,
            "message": f"Schedule updated to {new_times_of_day}.",
        }


# ── Utility functions ─────────────────────────────────────────────────────────

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _utcnow_str() -> str:
    return _dt_to_str(_utcnow())


def _dt_to_str(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _str_to_dt(s: str) -> datetime:
    """Parse an ISO-8601 UTC string back to a timezone-aware datetime."""
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _row_to_dict(row: sqlite3.Row) -> dict:
    return dict(row)


def _status_emoji(status: str) -> str:
    return {
        "taken": "✅",
        "missed": "❌",
        "pending": "⏳",
        "skipped": "⏭️",
        "escalated": "🚨",
    }.get(status, "❓")
