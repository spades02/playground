import streamlit as st
import json
import time
import db
from pipeline.models import ScoredDocument, RunConfig
from pipeline import steps as pipe
from kb import KBContext

STEP_REASONS = {
    "step1": ["wrong_abstraction_level", "wrong_type", "score_too_high", "score_too_low",
               "evidence_misquoted", "should_not_be_a_trend", "missed_other_trends", "other"],
    "step2": ["wrong_skill_nature", "wrong_granularity", "not_vet_relevant", "score_too_high",
               "score_too_low", "evidence_misquoted", "should_not_be_a_skill", "missed_other_skills", "other"],
    "step3": ["should_have_merged", "shouldnt_have_merged", "wrong_hierarchy_direction", "other"],
    "step35": ["factual_error", "wrong_tone", "missing_context", "narrative_inaccurate", "other"],
    "step4": ["wrong_primary", "wrong_secondary", "should_be_uncategorized", "other"],
    "step5": ["wrong_skill_nature", "not_vet_relevant", "too_generic", "too_specific", "missed_skills", "other"],
    "step6": ["should_have_merged", "shouldnt_have_merged", "other"],
    "step7": ["aggregation_wrong", "recency_off", "other"],
}


def render_test_view(api_key: str):
    docs = db.list_documents()
    if not docs:
        st.info("No documents in the library yet. Add one in the Library tab first.")
        return

    doc_opts = {d["document_id"]: f"{d['name']} ({d['publisher']})" for d in docs}
    default_idx = 0
    if "test_doc_id" in st.session_state and st.session_state["test_doc_id"] in doc_opts:
        default_idx = list(doc_opts.keys()).index(st.session_state["test_doc_id"])

    col1, col2 = st.columns([3, 1])
    with col1:
        selected_id = st.selectbox(
            "Select document to test",
            list(doc_opts.keys()),
            format_func=lambda x: doc_opts[x],
            index=default_idx,
            key="test_doc_select",
        )
    with col2:
        mode = st.radio("Mode", ["Isolated", "Cumulative"], horizontal=True, key="test_mode")
        if mode == "Isolated":
            st.caption("KB resets before this run — dedup starts fresh.")
        else:
            counts = db.kb_counts()
            st.caption(f"Uses persistent KB: {counts['trends']} trends, {counts['skills']} skills.")

    doc = db.get_document(selected_id)
    if not doc:
        st.error("Document not found.")
        return

    tag_colors = {
        "skills-primary": "#2d8a4e", "skills-supportive": "#1565c0",
        "trend-primary": "#e65100", "general": "#757575",
    }
    tag = doc.get("derived_tag", "general")
    st.markdown(
        f"**{doc['name']}** &nbsp;"
        f'<span style="background:{tag_colors.get(tag,"#757")}; color:white; padding:2px 8px; border-radius:10px; font-size:11px">{tag}</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Publisher: {doc.get('publisher','—')} · "
        f"SR:{doc.get('sector_relevance',0):.0f} "
        f"TS:{doc.get('trend_signal',0):.0f} "
        f"VS:{doc.get('vet_signal',0):.0f} "
        f"SC:{doc.get('source_credibility',0):.0f} · "
        f"{doc.get('language','?')}"
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        run_btn = st.button(
            "▶ Run pipeline",
            type="primary",
            disabled=not api_key,
            key="run_pipeline_btn",
        )
    with c2:
        if mode == "Cumulative" and st.button("🗑️ Reset KB", key="reset_kb_btn"):
            if st.session_state.get("confirm_reset_kb"):
                db.kb_clear()
                st.session_state.pop("confirm_reset_kb", None)
                st.success("KB cleared.")
                st.rerun()
            else:
                st.session_state["confirm_reset_kb"] = True
                st.warning("Click again to confirm KB reset.")

    if not api_key:
        st.warning("Set OPENROUTER_API_KEY in .env to run the pipeline.")
        return

    st.divider()

    # Show previous runs
    runs = db.list_runs(selected_id)
    if runs and not run_btn:
        latest_run = runs[0]
        if latest_run["status"] == "completed":
            st.success(f"Last run: {latest_run['run_id']} ({latest_run['completed_at'][:19]})")
            _render_run_results(latest_run, doc)
        return

    if run_btn:
        _execute_pipeline(doc, api_key, mode.lower(), selected_id)


def _execute_pipeline(doc: dict, api_key: str, mode: str, doc_id: str):
    config = RunConfig(
        openrouter_api_key=api_key,
        model_sonnet="anthropic/claude-sonnet-4-6",
        model_haiku="anthropic/claude-3-5-haiku",
        model_embedding="openai/text-embedding-3-small",
    )

    scored_doc = ScoredDocument(
        document_id=doc["document_id"],
        name=doc["name"],
        publisher=doc.get("publisher", ""),
        content_text=doc.get("content_text", ""),
        language=doc.get("language", "NL"),
        sector_relevance=float(doc.get("sector_relevance", 7)),
        trend_signal=float(doc.get("trend_signal", 7)),
        vet_signal=float(doc.get("vet_signal", 7)),
        source_credibility=float(doc.get("source_credibility", 7)),
        derived_tag=doc.get("derived_tag", "general"),
        url=doc.get("url", ""),
    )

    run_id = db.create_run(doc_id, mode)
    kb = KBContext(mode=mode, load_from_db=(mode == "cumulative"))

    st.info(f"Run ID: `{run_id}` | Mode: **{mode}** | KB start: {kb.trend_count} trends, {kb.skill_count} skills")

    # ── Step 1 ──
    p1 = st.empty()
    p1.markdown("⏳ **Step 1: Trend Extraction** — running...")
    t0 = time.time()
    try:
        r1 = pipe.step1_extract_trends(scored_doc, config)
        db.save_step_output(run_id, "step1", _serialize_step1(r1),
                            r1.latency_ms, r1.model_used, r1.tokens_in, r1.tokens_out)
        p1.markdown(f"✅ **Step 1: Trend Extraction** — {len(r1.trends)} trends, {len(r1.rejected)} rejected ({r1.latency_ms}ms)")
    except Exception as e:
        p1.markdown(f"❌ **Step 1: Trend Extraction** — Error: {e}")
        db.finish_run(run_id, "failed", str(e))
        return
    _render_step1(r1, run_id, doc_id)

    # ── Step 2 ──
    p2 = st.empty()
    p2.markdown("⏳ **Step 2: Skill Extraction** — running...")
    try:
        r2 = pipe.step2_extract_skills(scored_doc, config)
        db.save_step_output(run_id, "step2", _serialize_step2(r2),
                            r2.latency_ms, r2.model_used, r2.tokens_in, r2.tokens_out)
        p2.markdown(f"✅ **Step 2: Direct Skill Extraction** — {len(r2.skills)} skills, {len(r2.rejected)} rejected ({r2.latency_ms}ms)")
    except Exception as e:
        p2.markdown(f"❌ **Step 2** — Error: {e}")
        db.finish_run(run_id, "failed", str(e))
        return
    _render_step2(r2, run_id, doc_id)

    # ── Step 3: Trend Dedup ──
    p3 = st.empty()
    p3.markdown("⏳ **Step 3: Trend Dedup & KB** — running...")
    try:
        kb_trends = kb.get_trends()
        r3, new_trends = pipe.step3_dedup_trends(r1.trends, kb_trends, config)
        for ct in new_trends:
            kb.add_trend(ct, doc_id)
        db.save_step_output(run_id, "step3", _serialize_step3(r3), r3.latency_ms)
        p3.markdown(f"✅ **Step 3: Trend Dedup** — {r3.new_trends} new, {r3.merged_trends} merged ({r3.latency_ms}ms)")
    except Exception as e:
        p3.markdown(f"❌ **Step 3** — Error: {e}")
        db.finish_run(run_id, "failed", str(e))
        return
    _render_step3(r3, run_id, doc_id)

    # ── Step 4: Classify ──
    current_trends = [ct for ct in kb.get_trends() if ct.trend_id in {d.result_id for d in r3.decisions if d.action == "create_new"}]
    p4 = st.empty()
    p4.markdown("⏳ **Step 4: Trend Classification** — running...")
    r4 = None
    try:
        if current_trends:
            r4 = pipe.step4_classify(current_trends, config)
            # Apply to KB
            for clf in r4.classifications:
                kb.update_trend(clf.trend_id, category_id=clf.primary_category_id, category_name=clf.primary_category)
            db.save_step_output(run_id, "step4", _serialize_step4(r4), r4.latency_ms, r4.model_used)
            p4.markdown(f"✅ **Step 4: Classification** — {len(r4.classifications)} classified ({r4.latency_ms}ms)")
        else:
            p4.markdown("⏭️ **Step 4: Classification** — skipped (no new trends)")
    except Exception as e:
        p4.markdown(f"❌ **Step 4** — Error: {e}")
    if r4:
        _render_step4(r4, run_id, doc_id)

    # ── Step 3.5: Synthesis ──
    p35 = st.empty()
    p35.markdown("⏳ **Step 3.5: Canonical Synthesis** — running...")
    r35 = None
    try:
        if current_trends:
            r35 = pipe.step35_synthesize(current_trends, r1, config)
            for syn in r35.syntheses:
                kb.update_trend(syn.trend_id, tagline=syn.tagline, narrative=syn.narrative)
            db.save_step_output(run_id, "step35", _serialize_step35(r35), r35.latency_ms, r35.model_used)
            p35.markdown(f"✅ **Step 3.5: Synthesis** — {len(r35.syntheses)} synthesised ({r35.latency_ms}ms)")
        else:
            p35.markdown("⏭️ **Step 3.5: Synthesis** — skipped")
    except Exception as e:
        p35.markdown(f"❌ **Step 3.5** — Error: {e}")
    if r35:
        _render_step35(r35, run_id, doc_id)

    # ── Step 5: Infer Skills ──
    enriched_trends = [ct for ct in kb.get_trends() if ct.trend_id in {d.result_id for d in r3.decisions if d.action == "create_new"}]
    p5 = st.empty()
    p5.markdown("⏳ **Step 5: Skill Inference** — running...")
    r5 = None
    try:
        if enriched_trends:
            r5 = pipe.step5_infer_skills(enriched_trends, config)
            db.save_step_output(run_id, "step5", _serialize_step5(r5), r5.latency_ms, r5.model_used)
            p5.markdown(f"✅ **Step 5: Skill Inference** — {len(r5.inferred_skills)} skills inferred ({r5.latency_ms}ms)")
        else:
            p5.markdown("⏭️ **Step 5** — skipped (no new trends)")
    except Exception as e:
        p5.markdown(f"❌ **Step 5** — Error: {e}")
    if r5:
        _render_step5(r5, run_id, doc_id)

    # ── Step 6: Skill Dedup ──
    all_skills = list(r2.skills) if r2.skills else []
    inferred = r5.inferred_skills if r5 else []
    from pipeline.models import CanonicalSkill
    skill_candidates = [
        CanonicalSkill(skill_id="", name=s.name, skill_nature=s.skill_nature,
                       skill_type=s.skill_type, granularity=s.granularity, strength=s.strength)
        for s in all_skills
    ] + inferred

    p6 = st.empty()
    p6.markdown("⏳ **Step 6: Skill Dedup** — running...")
    r6 = None
    try:
        if skill_candidates:
            kb_skills = kb.get_skills()
            r6, new_skills = pipe.step6_dedup_skills(skill_candidates, kb_skills, config)
            for cs in new_skills:
                kb.add_skill(cs, doc_id)
            db.save_step_output(run_id, "step6", _serialize_step6(r6), r6.latency_ms)
            p6.markdown(f"✅ **Step 6: Skill Dedup** — {r6.new_skills} new, {r6.merged_skills} merged ({r6.latency_ms}ms)")
        else:
            p6.markdown("⏭️ **Step 6** — skipped (no skills)")
    except Exception as e:
        p6.markdown(f"❌ **Step 6** — Error: {e}")
    if r6:
        _render_step6(r6, run_id, doc_id)

    # ── Step 7: Score ──
    p7 = st.empty()
    p7.markdown("⏳ **Step 7: Deterministic Scoring** — running...")
    try:
        all_ct = kb.get_trends()
        all_cs = kb.get_skills()
        from pipeline.models import ScoredDocument as SD
        r7 = pipe.step7_score(all_ct, all_cs, scored_doc, config)
        db.save_step_output(run_id, "step7", {"trends_scored": r7.trends_scored, "skills_scored": r7.skills_scored}, r7.latency_ms)
        p7.markdown(f"✅ **Step 7: Scoring** — {r7.trends_scored} trends, {r7.skills_scored} skills scored ({r7.latency_ms}ms)")
        with st.expander("📊 Step 7: Scoring — assessment", expanded=False):
            _step_note("step7", run_id, doc_id)
    except Exception as e:
        p7.markdown(f"❌ **Step 7** — Error: {e}")

    # Finish
    db.finish_run(run_id, "completed", summary={
        "trends_extracted": len(r1.trends),
        "skills_direct": len(r2.skills),
        "trends_new": r3.new_trends,
        "skills_inferred": len(r5.inferred_skills) if r5 else 0,
    })
    from datetime import datetime as _dt
    db.update_document(doc_id, last_tested_at=_dt.utcnow().isoformat())

    st.success(f"✅ Pipeline complete! Run ID: `{run_id}`")

    # Final KB summary
    counts = db.kb_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("KB Trends", counts["trends"])
    c2.metric("KB Skills", counts["skills"])
    c3.metric("Trends extracted", len(r1.trends))
    c4.metric("Skills total", len(r2.skills) + (len(r5.inferred_skills) if r5 else 0))


# ─── Render step results ──────────────────────────────────────────────────────

def _step_note(step: str, run_id: str, doc_id: str):
    """Step-level overall assessment field (saved with scope='step')."""
    note = st.text_area(
        "Overall assessment of this step on this document (optional)",
        key=f"stepnote_{step}_{run_id}",
        height=68,
        placeholder="e.g. Step 1 missed the AI adoption theme entirely; too focused on compliance trends.",
    )
    if st.button("Save step assessment", key=f"stepnote_btn_{step}_{run_id}"):
        if note.strip():
            db.save_feedback(
                doc_id=doc_id, run_id=run_id, step_name=step,
                verdict="note", reason="", note=note.strip(),
                item_id="", item_name="overall", scope="step",
            )
            st.success("Step assessment saved!")
        else:
            st.warning("Nothing to save — write an assessment first.")


def _feedback_controls(key_prefix: str, run_id: str, doc_id: str,
                        step: str, item_name: str, item_id: str = ""):
    step_key = step.replace(".", "")
    reasons = STEP_REASONS.get(step_key, ["other"])
    with st.expander("💬 Give feedback", expanded=False):
        verdict = st.radio(
            "Verdict", ["✓ Correct", "✗ Wrong", "🤔 Partial"],
            horizontal=True, key=f"v_{key_prefix}"
        )
        reason = ""
        if verdict != "✓ Correct":
            reason = st.selectbox("Reason", reasons, key=f"r_{key_prefix}")
        note = st.text_input("Note (optional)", key=f"n_{key_prefix}")
        if st.button("Save feedback", key=f"fb_{key_prefix}"):
            verdict_val = verdict.split()[1].lower() if " " in verdict else "correct"
            db.save_feedback(
                doc_id=doc_id, run_id=run_id, step_name=step,
                verdict=verdict_val, reason=reason, note=note,
                item_id=item_id, item_name=item_name, scope="item",
            )
            st.success("Saved!")


def _render_step1(r1, run_id, doc_id):
    with st.expander(f"📊 Step 1 results — {len(r1.trends)} trends", expanded=True):
        for i, t in enumerate(r1.trends):
            with st.container():
                st.markdown(f"**TREND {i+1}: {t.title}**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Trending", f"{t.trending_score:.0f}/10")
                c2.metric("Impact", f"{t.impact_score:.0f}/10")
                c3.metric("Urgency", f"{t.urgency_score:.0f}/10")
                c4.metric("Effort", f"{t.effort_score:.0f}/10")
                st.caption(f"Level: {t.abstraction_level} · Type: {t.trend_type}")
                if t.evidence_nl:
                    st.markdown(f"**Evidence (NL):** *\"{t.evidence_nl[:300]}\"*")
                if t.evidence_en:
                    st.markdown(f"**Translation:** *\"{t.evidence_en[:300]}\"*")
                if t.rationale:
                    st.caption(f"Rationale: {t.rationale}")
                _feedback_controls(f"s1_t{i}", run_id, doc_id, "step1", t.title, f"s1_{i}")
                st.divider()

        if r1.rejected:
            with st.expander(f"🚫 Rejected candidates ({len(r1.rejected)})"):
                for r in r1.rejected:
                    st.markdown(f"- **{r.title}** — {r.rejection_reason}")

        with st.expander("📋 Raw JSON"):
            st.code(r1.raw_output[:3000], language="json")

        st.divider()
        _step_note("step1", run_id, doc_id)


def _render_step2(r2, run_id, doc_id):
    with st.expander(f"🛠️ Step 2 results — {len(r2.skills)} skills", expanded=True):
        for i, s in enumerate(r2.skills):
            with st.container():
                st.markdown(f"**SKILL {i+1}: {s.name}**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Nature", s.skill_nature)
                c2.metric("Type", s.skill_type)
                c3.metric("Granularity", s.granularity)
                c4.metric("Strength", f"{s.strength:.1f}")
                if s.evidence_nl:
                    st.markdown(f"**Evidence (NL):** *\"{s.evidence_nl[:300]}\"*")
                if s.rationale:
                    st.caption(f"Rationale: {s.rationale}")
                _feedback_controls(f"s2_s{i}", run_id, doc_id, "step2", s.name, f"s2_{i}")
                st.divider()

        if r2.rejected:
            with st.expander(f"🚫 Rejected ({len(r2.rejected)})"):
                for r in r2.rejected:
                    st.markdown(f"- **{r.name}** — {r.rejection_reason}")

        st.divider()
        _step_note("step2", run_id, doc_id)


def _render_step3(r3, run_id, doc_id):
    with st.expander(f"🔀 Step 3 results — {r3.new_trends} new, {r3.merged_trends} merged", expanded=False):
        for i, d in enumerate(r3.decisions):
            action_icon = {"create_new": "🆕", "auto_merge": "🔗", "merge_into": "⚖️"}.get(d.action, "?")
            st.markdown(f"{action_icon} **{d.candidate_title}** → `{d.action}`")
            if d.merged_into_title:
                st.caption(f"Merged into: {d.merged_into_title} (sim={d.similarity_score:.3f})")
            if d.judge_reasoning:
                st.caption(f"Judge: {d.judge_reasoning}")
            if d.top_similar:
                st.caption(f"Top similar: " + ", ".join(f"{x['title'][:40]} ({x['sim']:.3f})" for x in d.top_similar[:2]))
            _feedback_controls(f"s3_{i}", run_id, doc_id, "step3", d.candidate_title, f"s3_{i}")
            st.divider()

        _step_note("step3", run_id, doc_id)


def _render_step4(r4, run_id, doc_id):
    with st.expander(f"🏷️ Step 4 results — {len(r4.classifications)} classified", expanded=False):
        for i, c in enumerate(r4.classifications):
            st.markdown(f"**{c.trend_id[:12]}...** → **{c.primary_category}**")
            if c.secondary_categories:
                st.caption(f"Secondary: {', '.join(c.secondary_categories)}")
            st.caption(f"Reasoning: {c.reasoning}")
            _feedback_controls(f"s4_{i}", run_id, doc_id, "step4", c.trend_id, f"s4_{i}")
            st.divider()

        _step_note("step4", run_id, doc_id)


def _render_step35(r35, run_id, doc_id):
    with st.expander(f"📝 Step 3.5 results — {len(r35.syntheses)} synthesised", expanded=False):
        for i, s in enumerate(r35.syntheses):
            st.markdown(f"**Trend {s.trend_id[:12]}...**")
            if s.tagline:
                st.info(f"💡 {s.tagline}")
            if s.narrative:
                st.write(s.narrative)
            if s.implications:
                st.markdown("**Implications for VET/MBO:**")
                for impl in s.implications:
                    icon = "📌" if impl.get("type") == "source_backed" else "💭"
                    st.markdown(f"{icon} {impl.get('text', '')}")
            _feedback_controls(f"s35_{i}", run_id, doc_id, "step35", s.trend_id, f"s35_{i}")
            st.divider()

        _step_note("step35", run_id, doc_id)


def _render_step5(r5, run_id, doc_id):
    with st.expander(f"🌱 Step 5 results — {len(r5.inferred_skills)} skills inferred", expanded=False):
        for pt in r5.per_trend:
            st.markdown(f"**From trend: {pt['trend_title'][:60]}**")
            for i, sk in enumerate(pt.get("skills", [])):
                st.markdown(f"→ **{sk.name}** ({sk.skill_nature}, {sk.granularity}, str={sk.strength:.1f})")
            if "error" in pt:
                st.error(f"Error: {pt['error']}")
            st.divider()

        _step_note("step5", run_id, doc_id)


def _render_step6(r6, run_id, doc_id):
    with st.expander(f"🔀 Step 6 results — {r6.new_skills} new, {r6.merged_skills} merged", expanded=False):
        for i, d in enumerate(r6.decisions):
            action_icon = {"create_new": "🆕", "auto_merge": "🔗", "merge_into": "⚖️"}.get(d.action, "?")
            st.markdown(f"{action_icon} **{d.candidate_title}** → `{d.action}`")
            if d.merged_into_title:
                st.caption(f"Merged into: {d.merged_into_title} (sim={d.similarity_score:.3f})")
            _feedback_controls(f"s6_{i}", run_id, doc_id, "step6", d.candidate_title, f"s6_{i}")

        st.divider()
        _step_note("step6", run_id, doc_id)


def _render_run_results(run: dict, doc: dict):
    steps = db.get_run_steps(run["run_id"])
    if not steps:
        st.info("No step data stored for this run.")
        return

    st.markdown(f"**Run `{run['run_id']}`** | Mode: {run['mode']} | {run.get('completed_at', '')[:19]}")

    for step in steps:
        output = json.loads(step["output_json"]) if step["output_json"] else {}
        step_name = step["step_name"]
        latency = step.get("latency_ms", 0)
        model = step.get("model_used", "")
        with st.expander(f"**{step_name.upper()}** — {latency}ms {('· ' + model) if model else ''}"):
            st.json(output)


# ─── Serializers ──────────────────────────────────────────────────────────────

def _serialize_step1(r):
    return {
        "trends": [{"title": t.title, "abstraction_level": t.abstraction_level,
                    "trending_score": t.trending_score, "impact_score": t.impact_score,
                    "urgency_score": t.urgency_score, "effort_score": t.effort_score,
                    "evidence_nl": t.evidence_nl[:200], "evidence_en": t.evidence_en[:200]} for t in r.trends],
        "rejected_count": len(r.rejected),
    }


def _serialize_step2(r):
    return {
        "skills": [{"name": s.name, "skill_nature": s.skill_nature,
                    "granularity": s.granularity, "strength": s.strength} for s in r.skills],
        "rejected_count": len(r.rejected),
    }


def _serialize_step3(r):
    return {
        "decisions": [{"candidate": d.candidate_title, "action": d.action,
                       "merged_into": d.merged_into_title, "sim": d.similarity_score} for d in r.decisions],
        "new": r.new_trends, "merged": r.merged_trends,
    }


def _serialize_step4(r):
    return {
        "classifications": [{"trend_id": c.trend_id, "category": c.primary_category,
                              "reasoning": c.reasoning} for c in r.classifications]
    }


def _serialize_step35(r):
    return {
        "syntheses": [{"trend_id": s.trend_id, "tagline": s.tagline,
                       "narrative": s.narrative, "implications_count": len(s.implications)} for s in r.syntheses]
    }


def _serialize_step5(r):
    return {
        "per_trend": [{"trend": pt["trend_title"], "skills": [sk.name for sk in pt.get("skills", [])]}
                      for pt in r.per_trend],
        "total_skills": len(r.inferred_skills),
    }


def _serialize_step6(r):
    return {
        "decisions": [{"candidate": d.candidate_title, "action": d.action,
                       "merged_into": d.merged_into_title} for d in r.decisions],
        "new": r.new_skills, "merged": r.merged_skills,
    }
