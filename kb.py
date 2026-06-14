"""In-memory KBContext for isolated mode; wraps db.py for cumulative mode."""
import json
from typing import List, Optional
from pipeline.models import CanonicalTrend, CanonicalSkill
from pipeline.steps import cosine_sim
import db


class KBContext:
    """In-memory KB for isolated mode. Loads from SQLite for cumulative."""

    def __init__(self, mode: str = "isolated", load_from_db: bool = False):
        self.mode = mode
        self._trends: List[CanonicalTrend] = []
        self._skills: List[CanonicalSkill] = []

        if mode == "cumulative" or load_from_db:
            self._load_from_db()

    def _load_from_db(self):
        for row in db.kb_get_all_trends():
            emb = json.loads(row["embedding_json"]) if row["embedding_json"] else None
            ct = CanonicalTrend(
                trend_id=row["trend_id"],
                title=row["title"],
                tagline=row.get("tagline") or "",
                narrative=row.get("narrative") or "",
                abstraction_level=row.get("abstraction_level") or "meso",
                trend_type=row.get("trend_type") or "technological",
                category_id=row.get("category_id"),
                category_name=row.get("category_name"),
                embedding=emb,
            )
            self._trends.append(ct)

        for row in db.kb_get_all_skills():
            emb = json.loads(row["embedding_json"]) if row["embedding_json"] else None
            cs = CanonicalSkill(
                skill_id=row["skill_id"],
                name=row["name"],
                description=row.get("description") or "",
                skill_nature=row.get("skill_nature") or "vaardigheid",
                skill_type=row.get("skill_type") or "technical",
                granularity=row.get("granularity") or "specific",
                strength=float(row.get("strength") or 0.8),
                parent_trend_id=row.get("parent_trend_id"),
                embedding=emb,
            )
            self._skills.append(cs)

    @property
    def trend_count(self) -> int:
        return len(self._trends)

    @property
    def skill_count(self) -> int:
        return len(self._skills)

    def get_trends(self) -> List[CanonicalTrend]:
        return list(self._trends)

    def get_skills(self) -> List[CanonicalSkill]:
        return list(self._skills)

    def add_trend(self, trend: CanonicalTrend, doc_id: str = ""):
        self._trends.append(trend)
        if self.mode == "cumulative":
            db.kb_add_trend(trend, doc_id)

    def update_trend(self, trend_id: str, **kwargs):
        for ct in self._trends:
            if ct.trend_id == trend_id:
                for k, v in kwargs.items():
                    if hasattr(ct, k):
                        setattr(ct, k, v)
                break
        if self.mode == "cumulative":
            db.kb_update_trend(trend_id, **kwargs)

    def add_skill(self, skill: CanonicalSkill, doc_id: str = ""):
        self._skills.append(skill)
        if self.mode == "cumulative":
            db.kb_add_skill(skill, doc_id)

    def find_similar_trends(self, embedding: List[float], top_k: int = 5) -> List[dict]:
        sims = []
        for ct in self._trends:
            if ct.embedding:
                sim = cosine_sim(embedding, ct.embedding)
                sims.append({"trend": ct, "sim": sim})
        sims.sort(key=lambda x: x["sim"], reverse=True)
        return sims[:top_k]

    def find_similar_skills(self, embedding: List[float], top_k: int = 5) -> List[dict]:
        sims = []
        for cs in self._skills:
            if cs.embedding:
                sim = cosine_sim(embedding, cs.embedding)
                sims.append({"skill": cs, "sim": sim})
        sims.sort(key=lambda x: x["sim"], reverse=True)
        return sims[:top_k]
