from dataclasses import dataclass, field
from typing import Optional, List, Literal


@dataclass
class ScoredDocument:
    document_id: str
    name: str
    publisher: str
    content_text: str
    language: str = "NL"
    sector_relevance: float = 7.0
    trend_signal: float = 7.0
    vet_signal: float = 7.0
    source_credibility: float = 7.0
    derived_tag: str = "general"
    url: Optional[str] = None
    publication_date: Optional[str] = None


@dataclass
class ExtractedTrend:
    title: str
    abstraction_level: Literal["micro", "meso", "macro", "global"] = "meso"
    trend_type: Literal["technological", "demographic", "regulatory", "economic", "social"] = "technological"
    trending_score: float = 5.0
    impact_score: float = 5.0
    urgency_score: float = 5.0
    effort_score: float = 5.0
    evidence_nl: str = ""
    evidence_en: str = ""
    rationale: str = ""
    rejected: bool = False
    rejection_reason: str = ""


@dataclass
class ExtractedSkill:
    name: str
    skill_nature: Literal["kennis", "vaardigheid", "houding"] = "vaardigheid"
    skill_type: str = "technical"
    granularity: Literal["specific", "intermediate", "foundational"] = "specific"
    strength: float = 0.8
    evidence_nl: str = ""
    evidence_en: str = ""
    rationale: str = ""
    rejected: bool = False
    rejection_reason: str = ""


@dataclass
class CanonicalTrend:
    trend_id: str
    title: str
    tagline: str = ""
    narrative: str = ""
    abstraction_level: str = "meso"
    trend_type: str = "technological"
    category_id: Optional[str] = None
    category_name: Optional[str] = None
    embedding: Optional[List[float]] = None
    trending_score: float = 5.0
    impact_score: float = 5.0
    urgency_score: float = 5.0
    effort_score: float = 5.0
    implications: List[str] = field(default_factory=list)


@dataclass
class CanonicalSkill:
    skill_id: str
    name: str
    description: str = ""
    skill_nature: str = "vaardigheid"
    skill_type: str = "technical"
    granularity: str = "specific"
    parent_trend_id: Optional[str] = None
    embedding: Optional[List[float]] = None
    strength: float = 0.8


@dataclass
class DedupDecision:
    candidate_title: str
    action: Literal["create_new", "merge_into", "auto_merge"]
    merged_into_id: Optional[str] = None
    merged_into_title: Optional[str] = None
    similarity_score: float = 0.0
    top_similar: List[dict] = field(default_factory=list)
    judge_reasoning: str = ""
    result_id: str = ""


@dataclass
class SynthesisResult:
    trend_id: str
    tagline: str = ""
    narrative: str = ""
    implications: List[dict] = field(default_factory=list)


@dataclass
class ClassificationResult:
    trend_id: str
    primary_category: str = ""
    primary_category_id: str = ""
    secondary_categories: List[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class Step1Result:
    trends: List[ExtractedTrend] = field(default_factory=list)
    rejected: List[ExtractedTrend] = field(default_factory=list)
    model_used: str = ""
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    raw_output: str = ""


@dataclass
class Step2Result:
    skills: List[ExtractedSkill] = field(default_factory=list)
    rejected: List[ExtractedSkill] = field(default_factory=list)
    model_used: str = ""
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    raw_output: str = ""


@dataclass
class Step3Result:
    decisions: List[DedupDecision] = field(default_factory=list)
    new_trends: int = 0
    merged_trends: int = 0
    latency_ms: int = 0


@dataclass
class Step4Result:
    classifications: List[ClassificationResult] = field(default_factory=list)
    latency_ms: int = 0
    model_used: str = ""


@dataclass
class Step35Result:
    syntheses: List[SynthesisResult] = field(default_factory=list)
    latency_ms: int = 0
    model_used: str = ""


@dataclass
class Step5Result:
    inferred_skills: List[CanonicalSkill] = field(default_factory=list)
    per_trend: List[dict] = field(default_factory=list)
    latency_ms: int = 0
    model_used: str = ""


@dataclass
class Step6Result:
    decisions: List[DedupDecision] = field(default_factory=list)
    new_skills: int = 0
    merged_skills: int = 0
    latency_ms: int = 0


@dataclass
class Step7Result:
    trends_scored: int = 0
    skills_scored: int = 0
    latency_ms: int = 0


@dataclass
class RunConfig:
    openrouter_api_key: str = ""
    model_sonnet: str = "anthropic/claude-sonnet-4-6"
    model_haiku: str = "anthropic/claude-3-5-haiku"
    model_embedding: str = "openai/text-embedding-3-small"
    auto_merge_threshold: float = 0.92
    judge_threshold_low: float = 0.75
    max_trends: int = 7
    max_skills_direct: int = 8
    max_skills_inferred: int = 7
