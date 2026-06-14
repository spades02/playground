import sqlite3
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

DB_PATH = Path(__file__).parent / "playground.db"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    conn = get_conn()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS documents (
        document_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        publisher TEXT,
        url TEXT,
        publication_date TEXT,
        language TEXT DEFAULT 'NL',
        sector_relevance REAL DEFAULT 7,
        trend_signal REAL DEFAULT 7,
        vet_signal REAL DEFAULT 7,
        source_credibility REAL DEFAULT 7,
        derived_tag TEXT DEFAULT 'general',
        content_text TEXT NOT NULL,
        content_original BLOB,
        content_type TEXT,
        source_type TEXT,
        added_at TEXT NOT NULL,
        last_tested_at TEXT,
        metadata_json TEXT
    );

    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        document_id TEXT REFERENCES documents(document_id),
        started_at TEXT NOT NULL,
        completed_at TEXT,
        mode TEXT NOT NULL DEFAULT 'isolated',
        status TEXT NOT NULL DEFAULT 'running',
        error_message TEXT,
        summary_json TEXT
    );

    CREATE TABLE IF NOT EXISTS step_outputs (
        output_id TEXT PRIMARY KEY,
        run_id TEXT REFERENCES runs(run_id),
        step_name TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        latency_ms INTEGER,
        model_used TEXT,
        tokens_in INTEGER,
        tokens_out INTEGER,
        output_json TEXT NOT NULL,
        error_message TEXT
    );

    CREATE TABLE IF NOT EXISTS kb_trends (
        trend_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        tagline TEXT,
        narrative TEXT,
        abstraction_level TEXT,
        trend_type TEXT,
        category_id TEXT,
        category_name TEXT,
        trending_score REAL,
        impact_score REAL,
        urgency_score REAL,
        effort_score REAL,
        embedding_json TEXT,
        implications_json TEXT,
        first_seen_at TEXT,
        last_updated_at TEXT,
        source_doc_id TEXT
    );

    CREATE TABLE IF NOT EXISTS kb_skills (
        skill_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT,
        skill_nature TEXT,
        skill_type TEXT,
        granularity TEXT,
        strength REAL,
        parent_trend_id TEXT,
        embedding_json TEXT,
        first_seen_at TEXT,
        last_updated_at TEXT,
        source_doc_id TEXT
    );

    CREATE TABLE IF NOT EXISTS feedback (
        feedback_id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        document_id TEXT REFERENCES documents(document_id),
        run_id TEXT REFERENCES runs(run_id),
        step_name TEXT NOT NULL,
        item_id TEXT,
        item_name TEXT,
        verdict TEXT,
        reason TEXT,
        note TEXT,
        feedback_scope TEXT DEFAULT 'item'
    );

    CREATE TABLE IF NOT EXISTS config (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at TEXT
    );
    """)
    conn.commit()
    conn.close()


# ─── Documents ───────────────────────────────────────────────────────────────

def derive_tag(sr: float, ts: float, vs: float) -> str:
    if vs >= 8 and vs > ts:
        return "skills-primary"
    if vs >= 6 and vs >= ts:
        return "skills-supportive"
    if ts >= 7 and ts > vs:
        return "trend-primary"
    return "general"


def add_document(
    name: str, publisher: str, content_text: str,
    language: str = "NL", url: str = "", publication_date: str = "",
    sector_relevance: float = 7, trend_signal: float = 7,
    vet_signal: float = 7, source_credibility: float = 7,
    content_type: str = "text", source_type: str = "upload",
    content_original: bytes = None,
) -> str:
    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    tag = derive_tag(sector_relevance, trend_signal, vet_signal)
    conn = get_conn()
    conn.execute("""
        INSERT INTO documents
        (document_id, name, publisher, url, publication_date, language,
         sector_relevance, trend_signal, vet_signal, source_credibility,
         derived_tag, content_text, content_original, content_type, source_type, added_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (doc_id, name, publisher, url, publication_date, language,
          sector_relevance, trend_signal, vet_signal, source_credibility,
          tag, content_text, content_original, content_type, source_type,
          datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()
    return doc_id


def get_document(doc_id: str) -> Optional[Dict]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM documents WHERE document_id=?", (doc_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_documents() -> List[Dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM documents ORDER BY added_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_document(doc_id: str, **kwargs):
    if not kwargs:
        return
    sets = ", ".join(f"{k}=?" for k in kwargs)
    vals = list(kwargs.values()) + [doc_id]
    conn = get_conn()
    conn.execute(f"UPDATE documents SET {sets} WHERE document_id=?", vals)
    conn.commit()
    conn.close()


def delete_document(doc_id: str):
    conn = get_conn()
    conn.execute("DELETE FROM documents WHERE document_id=?", (doc_id,))
    conn.commit()
    conn.close()


# ─── Runs ─────────────────────────────────────────────────────────────────────

def create_run(doc_id: str, mode: str = "isolated") -> str:
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    conn = get_conn()
    conn.execute("""
        INSERT INTO runs (run_id, document_id, started_at, mode, status)
        VALUES (?,?,?,?,?)
    """, (run_id, doc_id, datetime.utcnow().isoformat(), mode, "running"))
    conn.commit()
    conn.close()
    return run_id


def finish_run(run_id: str, status: str = "completed", error: str = "", summary: dict = None):
    conn = get_conn()
    conn.execute("""
        UPDATE runs SET completed_at=?, status=?, error_message=?, summary_json=?
        WHERE run_id=?
    """, (datetime.utcnow().isoformat(), status, error,
          json.dumps(summary) if summary else None, run_id))
    conn.commit()
    conn.close()


def save_step_output(run_id: str, step_name: str, output: dict,
                     latency_ms: int = 0, model_used: str = "",
                     tokens_in: int = 0, tokens_out: int = 0,
                     error: str = ""):
    conn = get_conn()
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT INTO step_outputs
        (output_id, run_id, step_name, started_at, completed_at, latency_ms,
         model_used, tokens_in, tokens_out, output_json, error_message)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    """, (f"out_{uuid.uuid4().hex[:8]}", run_id, step_name, now, now,
          latency_ms, model_used, tokens_in, tokens_out,
          json.dumps(output), error))
    conn.commit()
    conn.close()


def get_run_steps(run_id: str) -> List[Dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM step_outputs WHERE run_id=? ORDER BY started_at", (run_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_runs(doc_id: str = None) -> List[Dict]:
    conn = get_conn()
    if doc_id:
        rows = conn.execute("SELECT * FROM runs WHERE document_id=? ORDER BY started_at DESC", (doc_id,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM runs ORDER BY started_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── KB ───────────────────────────────────────────────────────────────────────

def kb_add_trend(trend, doc_id: str = ""):
    conn = get_conn()
    now = datetime.utcnow().isoformat()
    emb = json.dumps(trend.embedding) if trend.embedding else None
    conn.execute("""
        INSERT OR REPLACE INTO kb_trends
        (trend_id, title, tagline, narrative, abstraction_level, trend_type,
         category_id, category_name, trending_score, impact_score, urgency_score,
         effort_score, embedding_json, first_seen_at, last_updated_at, source_doc_id)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (trend.trend_id, trend.title, trend.tagline, trend.narrative,
          trend.abstraction_level, trend.trend_type,
          trend.category_id, trend.category_name,
          trend.trending_score, trend.impact_score,
          trend.urgency_score, trend.effort_score,
          emb, now, now, doc_id))
    conn.commit()
    conn.close()


def kb_update_trend(trend_id: str, **kwargs):
    if not kwargs:
        return
    sets = ", ".join(f"{k}=?" for k in kwargs)
    vals = list(kwargs.values()) + [trend_id]
    conn = get_conn()
    conn.execute(f"UPDATE kb_trends SET {sets} WHERE trend_id=?", vals)
    conn.commit()
    conn.close()


def kb_get_all_trends():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM kb_trends").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def kb_add_skill(skill, doc_id: str = ""):
    conn = get_conn()
    now = datetime.utcnow().isoformat()
    emb = json.dumps(skill.embedding) if skill.embedding else None
    conn.execute("""
        INSERT OR REPLACE INTO kb_skills
        (skill_id, name, description, skill_nature, skill_type, granularity,
         strength, parent_trend_id, embedding_json, first_seen_at, last_updated_at, source_doc_id)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, (skill.skill_id, skill.name, skill.description,
          skill.skill_nature, skill.skill_type, skill.granularity,
          skill.strength, skill.parent_trend_id, emb, now, now, doc_id))
    conn.commit()
    conn.close()


def kb_get_all_skills():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM kb_skills").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def kb_clear():
    conn = get_conn()
    conn.execute("DELETE FROM kb_trends")
    conn.execute("DELETE FROM kb_skills")
    conn.commit()
    conn.close()


def kb_counts() -> Dict[str, int]:
    conn = get_conn()
    trends = conn.execute("SELECT COUNT(*) FROM kb_trends").fetchone()[0]
    skills = conn.execute("SELECT COUNT(*) FROM kb_skills").fetchone()[0]
    conn.close()
    return {"trends": trends, "skills": skills}


# ─── Feedback ─────────────────────────────────────────────────────────────────

def save_feedback(
    doc_id: str, run_id: str, step_name: str,
    verdict: str, reason: str = "", note: str = "",
    item_id: str = "", item_name: str = "",
    scope: str = "item",
):
    conn = get_conn()
    conn.execute("""
        INSERT INTO feedback
        (feedback_id, timestamp, document_id, run_id, step_name,
         item_id, item_name, verdict, reason, note, feedback_scope)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    """, (f"fb_{uuid.uuid4().hex[:8]}", datetime.utcnow().isoformat(),
          doc_id, run_id, step_name, item_id, item_name,
          verdict, reason, note, scope))
    conn.commit()
    conn.close()


def list_feedback(doc_id: str = None, step: str = None, verdict: str = None) -> List[Dict]:
    conn = get_conn()
    wheres, vals = [], []
    if doc_id:
        wheres.append("document_id=?"); vals.append(doc_id)
    if step:
        wheres.append("step_name=?"); vals.append(step)
    if verdict:
        wheres.append("verdict=?"); vals.append(verdict)
    where = ("WHERE " + " AND ".join(wheres)) if wheres else ""
    rows = conn.execute(f"SELECT * FROM feedback {where} ORDER BY timestamp DESC", vals).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def feedback_summary() -> Dict:
    conn = get_conn()
    rows = conn.execute("SELECT verdict, COUNT(*) as cnt FROM feedback WHERE feedback_scope='item' GROUP BY verdict").fetchall()
    conn.close()
    total = sum(r["cnt"] for r in rows)
    return {"total": total, "by_verdict": {r["verdict"]: r["cnt"] for r in rows}}
