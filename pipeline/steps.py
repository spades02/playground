import json
import time
import uuid
import re
from typing import List, Optional, Tuple
import numpy as np

from openai import OpenAI

from .models import (
    ScoredDocument, RunConfig,
    ExtractedTrend, ExtractedSkill,
    CanonicalTrend, CanonicalSkill,
    DedupDecision, SynthesisResult, ClassificationResult,
    Step1Result, Step2Result, Step3Result, Step35Result,
    Step4Result, Step5Result, Step6Result, Step7Result,
)

TAXONOMY = [
    {"id": "AI_AUTOMATION", "name": "AI & Automation"},
    {"id": "CYBERSECURITY", "name": "Cybersecurity & Privacy"},
    {"id": "LABOUR_MARKET", "name": "Labour Market & Workforce"},
    {"id": "SKILLS_EDUCATION", "name": "Skills & Education"},
    {"id": "DIGITALIZATION", "name": "Digitalization & Infrastructure"},
    {"id": "SUSTAINABILITY", "name": "Sustainability & Green Tech"},
    {"id": "REGULATION", "name": "Regulation & Compliance"},
    {"id": "OTHER", "name": "Other"},
]


def _client(config: RunConfig) -> OpenAI:
    return OpenAI(
        api_key=config.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )


def _chat(client: OpenAI, model: str, system: str, user: str,
          max_tokens: int = 2000) -> Tuple[str, int, int]:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    content = resp.choices[0].message.content or ""
    tokens_in = resp.usage.prompt_tokens if resp.usage else 0
    tokens_out = resp.usage.completion_tokens if resp.usage else 0
    return content, tokens_in, tokens_out


def _parse_json(raw: str) -> any:
    raw = raw.strip()
    raw = re.sub(r'^```json\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw)
    raw = raw.strip()
    return json.loads(raw)


def _embed(client: OpenAI, model: str, text: str) -> List[float]:
    resp = client.embeddings.create(model=model, input=text[:8000])
    return resp.data[0].embedding


def cosine_sim(a: List[float], b: List[float]) -> float:
    av, bv = np.array(a), np.array(b)
    denom = np.linalg.norm(av) * np.linalg.norm(bv)
    if denom == 0:
        return 0.0
    return float(np.dot(av, bv) / denom)


# ─── STEP 1: Extract Trends ───────────────────────────────────────────────────

STEP1_SYSTEM = """You are an expert analyst of the Dutch ICT and VET (Vocational Education and Training) labour market.
Your task is to extract workplace TRENDS — market, technological, regulatory, or demographic developments — from documents.

Rules:
- Extract 3-7 distinct, high-signal trends. Quality over quantity.
- A trend describes a DEVELOPMENT or CHANGE in the external world (NOT a skill or competency).
- Each trend must be supported by a verbatim quote from the document.
- Titles must be in English, concise (max 12 words), action-oriented.
- Evidence quotes must be verbatim from the source (in the original language).
- Evidence_en must be an accurate English translation of the quote.
- abstraction_level: micro=company/role level, meso=sector level, macro=national, global=international
- trend_type: technological, demographic, regulatory, economic, social
- Score trending (speed of relevance growth), impact (significance if skill gap not addressed), urgency (time pressure), effort (VET-level difficulty to address) each 1-10.
- If a passage describes a skill/competency requirement rather than a trend, reject it.
- Output ONLY valid JSON. No prose outside the JSON."""

STEP1_USER = """Extract workplace trends from this document.

Document metadata:
- Publisher: {publisher}
- Language: {language}
- VET signal score: {vet_signal}/10
- Trend signal score: {trend_signal}/10
- Extraction tag: {derived_tag}

Document text:
---
{content}
---

Return JSON with this exact structure:
{{
  "trends": [
    {{
      "title": "English concise title (max 12 words)",
      "abstraction_level": "micro|meso|macro|global",
      "trend_type": "technological|demographic|regulatory|economic|social",
      "trending_score": 7,
      "impact_score": 8,
      "urgency_score": 6,
      "effort_score": 5,
      "evidence_nl": "Verbatim quote from source in original language",
      "evidence_en": "English translation of the quote",
      "rationale": "One sentence explaining why this is a significant trend for ICT/VET"
    }}
  ],
  "rejected": [
    {{
      "title": "What was considered but rejected",
      "rejection_reason": "Why rejected (e.g., describes a skill not a trend, too vague, not ICT-relevant)"
    }}
  ]
}}"""


def step1_extract_trends(doc: ScoredDocument, config: RunConfig) -> Step1Result:
    t0 = time.time()
    client = _client(config)

    content = doc.content_text[:12000]
    user = STEP1_USER.format(
        publisher=doc.publisher,
        language=doc.language,
        vet_signal=doc.vet_signal,
        trend_signal=doc.trend_signal,
        derived_tag=doc.derived_tag,
        content=content,
    )

    raw, tin, tout = _chat(client, config.model_sonnet, STEP1_SYSTEM, user, max_tokens=3000)
    latency = int((time.time() - t0) * 1000)

    try:
        data = _parse_json(raw)
        trends = [
            ExtractedTrend(
                title=t.get("title", ""),
                abstraction_level=t.get("abstraction_level", "meso"),
                trend_type=t.get("trend_type", "technological"),
                trending_score=float(t.get("trending_score", 5)),
                impact_score=float(t.get("impact_score", 5)),
                urgency_score=float(t.get("urgency_score", 5)),
                effort_score=float(t.get("effort_score", 5)),
                evidence_nl=t.get("evidence_nl", ""),
                evidence_en=t.get("evidence_en", ""),
                rationale=t.get("rationale", ""),
            )
            for t in data.get("trends", [])
        ]
        rejected = [
            ExtractedTrend(
                title=r.get("title", ""),
                rejected=True,
                rejection_reason=r.get("rejection_reason", ""),
            )
            for r in data.get("rejected", [])
        ]
    except Exception as e:
        trends, rejected = [], []
        raw = f"PARSE ERROR: {e}\n\nRaw:\n{raw}"

    return Step1Result(
        trends=trends,
        rejected=rejected,
        model_used=config.model_sonnet,
        latency_ms=latency,
        tokens_in=tin,
        tokens_out=tout,
        raw_output=raw,
    )


# ─── STEP 2: Extract Skills ───────────────────────────────────────────────────

STEP2_SYSTEM = """You are an expert analyst of Dutch VET (MBO) competency frameworks and ICT skill taxonomies.
Your task is to extract SKILLS directly mentioned in documents.

Rules:
- Extract 2-8 skills EXPLICITLY mentioned or strongly implied in the document.
- Skills must be actionable competencies a worker/student can develop (not abstract themes).
- skill_nature: kennis (knowledge/knowing), vaardigheid (skill/doing), houding (attitude/being)
- granularity: specific (very narrow e.g. "Configure Kubernetes pods"), intermediate (e.g. "Container orchestration"), foundational (broad e.g. "Cloud computing")
- strength: 0.5=weakly mentioned, 0.7=clearly mentioned, 1.0=central focus
- Evidence must be verbatim from the source.
- Output ONLY valid JSON."""

STEP2_USER = """Extract skills directly mentioned in this document.

Document: {publisher} | Language: {language} | Tag: {derived_tag}

Text:
---
{content}
---

Return JSON:
{{
  "skills": [
    {{
      "name": "Concise skill name in English (max 8 words)",
      "skill_nature": "kennis|vaardigheid|houding",
      "skill_type": "technical|methodological|social|management",
      "granularity": "specific|intermediate|foundational",
      "strength": 0.8,
      "evidence_nl": "Verbatim quote from source",
      "evidence_en": "English translation",
      "rationale": "Why this is a discrete VET-relevant skill"
    }}
  ],
  "rejected": [
    {{
      "name": "What was considered",
      "rejection_reason": "Why rejected"
    }}
  ]
}}"""


def step2_extract_skills(doc: ScoredDocument, config: RunConfig) -> Step2Result:
    t0 = time.time()
    client = _client(config)

    content = doc.content_text[:12000]
    user = STEP2_USER.format(
        publisher=doc.publisher,
        language=doc.language,
        derived_tag=doc.derived_tag,
        content=content,
    )

    raw, tin, tout = _chat(client, config.model_sonnet, STEP2_SYSTEM, user, max_tokens=2500)
    latency = int((time.time() - t0) * 1000)

    try:
        data = _parse_json(raw)
        skills = [
            ExtractedSkill(
                name=s.get("name", ""),
                skill_nature=s.get("skill_nature", "vaardigheid"),
                skill_type=s.get("skill_type", "technical"),
                granularity=s.get("granularity", "specific"),
                strength=float(s.get("strength", 0.8)),
                evidence_nl=s.get("evidence_nl", ""),
                evidence_en=s.get("evidence_en", ""),
                rationale=s.get("rationale", ""),
            )
            for s in data.get("skills", [])
        ]
        rejected = [
            ExtractedSkill(
                name=r.get("name", ""),
                rejected=True,
                rejection_reason=r.get("rejection_reason", ""),
            )
            for r in data.get("rejected", [])
        ]
    except Exception as e:
        skills, rejected = [], []
        raw = f"PARSE ERROR: {e}\n\nRaw:\n{raw}"

    return Step2Result(
        skills=skills,
        rejected=rejected,
        model_used=config.model_sonnet,
        latency_ms=latency,
        tokens_in=tin,
        tokens_out=tout,
        raw_output=raw,
    )


# ─── STEP 3: Trend Dedup ──────────────────────────────────────────────────────

STEP3_JUDGE_SYSTEM = """You are a deduplication judge for an ICT/VET trend knowledge base.
Decide whether two trend descriptions refer to the same underlying trend or are meaningfully distinct.
Output ONLY valid JSON."""

STEP3_JUDGE_USER = """Should these two trends be merged into one canonical trend?

CANDIDATE: "{title_a}"

EXISTING: "{title_b}"
Description: {desc_b}

Cosine similarity: {sim:.3f}

Consider: Do they describe the same market development? Or are they distinct (different scope, different driver, different sector impact)?

Return JSON:
{{"decision": "merge"|"keep_separate", "reasoning": "One sentence justification"}}"""


def step3_dedup_trends(
    trends: List[ExtractedTrend],
    kb_trends: List[CanonicalTrend],
    config: RunConfig,
) -> Tuple[Step3Result, List[CanonicalTrend]]:
    t0 = time.time()
    client = _client(config)
    decisions = []
    new_canonical: List[CanonicalTrend] = []
    all_kb = list(kb_trends)

    for trend in trends:
        embed = _embed(client, config.model_embedding, trend.title)

        # Find similar in KB
        similarities = []
        for ct in all_kb:
            if ct.embedding:
                sim = cosine_sim(embed, ct.embedding)
                similarities.append((sim, ct))
        similarities.sort(key=lambda x: x[0], reverse=True)
        top = similarities[:5]

        decision = DedupDecision(
            candidate_title=trend.title,
            action="create_new",
            top_similar=[{"title": ct.title, "sim": sim} for sim, ct in top[:3]],
        )

        if top and top[0][0] >= config.auto_merge_threshold:
            sim, best = top[0]
            decision.action = "auto_merge"
            decision.merged_into_id = best.trend_id
            decision.merged_into_title = best.title
            decision.similarity_score = sim
        elif top and top[0][0] >= config.judge_threshold_low:
            sim, best = top[0]
            # Ask judge
            judge_prompt = STEP3_JUDGE_USER.format(
                title_a=trend.title,
                title_b=best.title,
                desc_b=best.tagline or best.title,
                sim=sim,
            )
            raw, _, _ = _chat(client, config.model_haiku, STEP3_JUDGE_SYSTEM, judge_prompt, max_tokens=200)
            try:
                jd = _parse_json(raw)
                if jd.get("decision") == "merge":
                    decision.action = "merge_into"
                    decision.merged_into_id = best.trend_id
                    decision.merged_into_title = best.title
                    decision.similarity_score = sim
                    decision.judge_reasoning = jd.get("reasoning", "")
            except Exception:
                pass

        if decision.action == "create_new":
            new_ct = CanonicalTrend(
                trend_id=f"t_{uuid.uuid4().hex[:8]}",
                title=trend.title,
                abstraction_level=trend.abstraction_level,
                trend_type=trend.trend_type,
                trending_score=trend.trending_score,
                impact_score=trend.impact_score,
                urgency_score=trend.urgency_score,
                effort_score=trend.effort_score,
                embedding=embed,
            )
            decision.result_id = new_ct.trend_id
            all_kb.append(new_ct)
            new_canonical.append(new_ct)
        else:
            decision.result_id = decision.merged_into_id or ""

        decisions.append(decision)

    new_count = sum(1 for d in decisions if d.action == "create_new")
    merged_count = len(decisions) - new_count

    return Step3Result(
        decisions=decisions,
        new_trends=new_count,
        merged_trends=merged_count,
        latency_ms=int((time.time() - t0) * 1000),
    ), new_canonical


# ─── STEP 4: Classify ─────────────────────────────────────────────────────────

STEP4_SYSTEM = """You classify ICT/VET workplace trends into a taxonomy.
Output ONLY valid JSON."""

STEP4_USER = """Classify this trend into the taxonomy.

Trend: "{title}"
Context: {tagline}

Taxonomy:
{taxonomy}

Return JSON:
{{"primary_category_id": "AI_AUTOMATION", "primary_category_name": "AI & Automation", "secondary_categories": [], "reasoning": "One sentence"}}"""


def step4_classify(
    trends: List[CanonicalTrend],
    config: RunConfig,
) -> Step4Result:
    t0 = time.time()
    client = _client(config)
    classifications = []
    taxonomy_str = "\n".join(f"- {t['id']}: {t['name']}" for t in TAXONOMY)

    for ct in trends:
        user = STEP4_USER.format(
            title=ct.title,
            tagline=ct.tagline or ct.title,
            taxonomy=taxonomy_str,
        )
        raw, _, _ = _chat(client, config.model_haiku, STEP4_SYSTEM, user, max_tokens=300)
        try:
            data = _parse_json(raw)
            classifications.append(ClassificationResult(
                trend_id=ct.trend_id,
                primary_category=data.get("primary_category_name", ""),
                primary_category_id=data.get("primary_category_id", ""),
                secondary_categories=data.get("secondary_categories", []),
                reasoning=data.get("reasoning", ""),
            ))
        except Exception as e:
            classifications.append(ClassificationResult(
                trend_id=ct.trend_id,
                primary_category="Other",
                primary_category_id="OTHER",
                reasoning=f"Parse error: {e}",
            ))

    return Step4Result(
        classifications=classifications,
        latency_ms=int((time.time() - t0) * 1000),
        model_used=config.model_haiku,
    )


# ─── STEP 3.5: Synthesize ─────────────────────────────────────────────────────

STEP35_SYSTEM = """You synthesize ICT/VET workplace trends into clear, actionable summaries for MBO educators and policy makers.
Output ONLY valid JSON."""

STEP35_USER = """Synthesize this trend.

Title: "{title}"
Category: {category}
Evidence: {evidence}

Create:
- tagline: One punchy sentence (max 15 words) capturing the trend's essence
- narrative: 2-3 sentences giving context, scale, and timeline. Concrete and specific.
- implications: Exactly 3 implications for VET/MBO:
  - implication_1: source_backed (grounded in the evidence provided)
  - implication_2: inferred (logical consequence for VET institutions)
  - implication_3: inferred (consequence for learners/workers)

Return JSON:
{{
  "tagline": "...",
  "narrative": "...",
  "implications": [
    {{"type": "source_backed", "text": "..."}},
    {{"type": "inferred", "text": "..."}},
    {{"type": "inferred", "text": "..."}}
  ]
}}"""


def step35_synthesize(
    trends: List[CanonicalTrend],
    step1_result: Step1Result,
    config: RunConfig,
) -> Step35Result:
    t0 = time.time()
    client = _client(config)
    syntheses = []

    title_to_evidence = {t.title: t.evidence_en for t in step1_result.trends}

    for ct in trends:
        evidence = title_to_evidence.get(ct.title, "")
        user = STEP35_USER.format(
            title=ct.title,
            category=ct.category_name or "ICT/VET",
            evidence=evidence or "See document context",
        )
        raw, _, _ = _chat(client, config.model_sonnet, STEP35_SYSTEM, user, max_tokens=800)
        try:
            data = _parse_json(raw)
            syntheses.append(SynthesisResult(
                trend_id=ct.trend_id,
                tagline=data.get("tagline", ""),
                narrative=data.get("narrative", ""),
                implications=data.get("implications", []),
            ))
        except Exception as e:
            syntheses.append(SynthesisResult(
                trend_id=ct.trend_id,
                tagline=ct.title,
                narrative=f"Synthesis failed: {e}",
            ))

    return Step35Result(
        syntheses=syntheses,
        latency_ms=int((time.time() - t0) * 1000),
        model_used=config.model_sonnet,
    )


# ─── STEP 5: Infer Skills ─────────────────────────────────────────────────────

STEP5_SYSTEM = """You are an expert in Dutch VET (MBO) competency frameworks and ICT skill taxonomies.
Given a canonical ICT/VET workplace trend, infer the skills workers and learners must develop to respond to it.
Output ONLY valid JSON."""

STEP5_USER = """Infer VET-relevant skills from this workplace trend.

Trend: "{title}"
Tagline: {tagline}
Narrative: {narrative}
Category: {category}

Rules:
- Infer 3-7 distinct skills workers/learners need to address this trend
- Skills must be learnable at MBO level (VET, ages 16-30+)
- Mix of kennis, vaardigheid, houding
- Include a range of granularity (specific, intermediate, foundational)
- strength: how strongly this trend demands this skill (0.5-1.0)
- skill_type: technical, methodological, social, management

Return JSON:
{{
  "skills": [
    {{
      "name": "Concise skill name in English (max 8 words)",
      "skill_nature": "kennis|vaardigheid|houding",
      "skill_type": "technical|methodological|social|management",
      "granularity": "specific|intermediate|foundational",
      "strength": 0.8,
      "rationale": "Why this trend demands this skill at MBO level"
    }}
  ]
}}"""


def step5_infer_skills(
    trends: List[CanonicalTrend],
    config: RunConfig,
) -> Step5Result:
    t0 = time.time()
    client = _client(config)
    all_skills: List[CanonicalSkill] = []
    per_trend = []

    for ct in trends:
        user = STEP5_USER.format(
            title=ct.title,
            tagline=ct.tagline or ct.title,
            narrative=ct.narrative or "",
            category=ct.category_name or "ICT/VET",
        )
        raw, _, _ = _chat(client, config.model_sonnet, STEP5_SYSTEM, user, max_tokens=2000)
        try:
            data = _parse_json(raw)
            skills = []
            for s in data.get("skills", []):
                skill = CanonicalSkill(
                    skill_id=f"s_{uuid.uuid4().hex[:8]}",
                    name=s.get("name", ""),
                    skill_nature=s.get("skill_nature", "vaardigheid"),
                    skill_type=s.get("skill_type", "technical"),
                    granularity=s.get("granularity", "specific"),
                    strength=float(s.get("strength", 0.8)),
                    parent_trend_id=ct.trend_id,
                )
                skills.append(skill)
                all_skills.append(skill)
            per_trend.append({
                "trend_id": ct.trend_id,
                "trend_title": ct.title,
                "skills": skills,
                "count": len(skills),
            })
        except Exception as e:
            per_trend.append({
                "trend_id": ct.trend_id,
                "trend_title": ct.title,
                "skills": [],
                "error": str(e),
            })

    return Step5Result(
        inferred_skills=all_skills,
        per_trend=per_trend,
        latency_ms=int((time.time() - t0) * 1000),
        model_used=config.model_sonnet,
    )


# ─── STEP 6: Skill Dedup ──────────────────────────────────────────────────────

STEP6_JUDGE_SYSTEM = """You are a deduplication judge for an ICT/VET skill knowledge base.
Decide if two skills refer to the same competency or are meaningfully distinct.
Output ONLY valid JSON."""

STEP6_JUDGE_USER = """Should these two skills be merged?

CANDIDATE: "{name_a}" ({nature_a}, {granularity_a})

EXISTING: "{name_b}" ({nature_b}, {granularity_b})

Cosine similarity: {sim:.3f}

Return JSON:
{{"decision": "merge"|"keep_separate", "reasoning": "One sentence"}}"""


def step6_dedup_skills(
    skills: List[CanonicalSkill],
    kb_skills: List[CanonicalSkill],
    config: RunConfig,
) -> Tuple[Step6Result, List[CanonicalSkill]]:
    t0 = time.time()
    client = _client(config)
    decisions = []
    new_canonical: List[CanonicalSkill] = []
    all_kb = list(kb_skills)

    for skill in skills:
        embed = _embed(client, config.model_embedding, skill.name)

        similarities = []
        for cs in all_kb:
            if cs.embedding:
                sim = cosine_sim(embed, cs.embedding)
                similarities.append((sim, cs))
        similarities.sort(key=lambda x: x[0], reverse=True)
        top = similarities[:5]

        decision = DedupDecision(
            candidate_title=skill.name,
            action="create_new",
            top_similar=[{"title": cs.name, "sim": sim} for sim, cs in top[:3]],
        )

        if top and top[0][0] >= config.auto_merge_threshold:
            sim, best = top[0]
            decision.action = "auto_merge"
            decision.merged_into_id = best.skill_id
            decision.merged_into_title = best.name
            decision.similarity_score = sim
        elif top and top[0][0] >= config.judge_threshold_low:
            sim, best = top[0]
            judge_prompt = STEP6_JUDGE_USER.format(
                name_a=skill.name,
                nature_a=skill.skill_nature,
                granularity_a=skill.granularity,
                name_b=best.name,
                nature_b=best.skill_nature,
                granularity_b=best.granularity,
                sim=sim,
            )
            raw, _, _ = _chat(client, config.model_haiku, STEP6_JUDGE_SYSTEM, judge_prompt, max_tokens=200)
            try:
                jd = _parse_json(raw)
                if jd.get("decision") == "merge":
                    decision.action = "merge_into"
                    decision.merged_into_id = best.skill_id
                    decision.merged_into_title = best.name
                    decision.similarity_score = sim
                    decision.judge_reasoning = jd.get("reasoning", "")
            except Exception:
                pass

        if decision.action == "create_new":
            skill.embedding = embed
            skill.skill_id = f"s_{uuid.uuid4().hex[:8]}"
            decision.result_id = skill.skill_id
            all_kb.append(skill)
            new_canonical.append(skill)
        else:
            decision.result_id = decision.merged_into_id or ""

        decisions.append(decision)

    new_count = sum(1 for d in decisions if d.action == "create_new")
    merged_count = len(decisions) - new_count

    return Step6Result(
        decisions=decisions,
        new_skills=new_count,
        merged_skills=merged_count,
        latency_ms=int((time.time() - t0) * 1000),
    ), new_canonical


# ─── STEP 7: Deterministic Score ──────────────────────────────────────────────

def step7_score(
    trends: List[CanonicalTrend],
    skills: List[CanonicalSkill],
    doc: ScoredDocument,
    config: RunConfig,
) -> Step7Result:
    t0 = time.time()
    for ct in trends:
        # Blend AI scores with document credibility
        credibility_weight = doc.source_credibility / 10.0
        ct.impact_score = round(ct.impact_score * credibility_weight + ct.impact_score * (1 - credibility_weight * 0.2), 2)
    for cs in skills:
        pass  # Skills inherit from trends; scores already set
    return Step7Result(
        trends_scored=len(trends),
        skills_scored=len(skills),
        latency_ms=int((time.time() - t0) * 1000),
    )
