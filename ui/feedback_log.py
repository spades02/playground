import streamlit as st
import csv
import io
import db

VERDICT_ICONS = {"correct": "✅", "wrong": "❌", "partial": "🤔"}


def render_feedback_log():
    st.subheader("Feedback Log")

    docs = db.list_documents()
    doc_map = {d["document_id"]: d["name"] for d in docs}
    doc_opts = {"All": None} | {d["name"]: d["document_id"] for d in docs}

    # Filters
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        filter_doc_name = st.selectbox("Document", list(doc_opts.keys()), key="fb_doc")
        filter_doc = doc_opts[filter_doc_name]
    with fc2:
        filter_step = st.selectbox(
            "Step", ["All", "step1", "step2", "step3", "step35", "step4", "step5", "step6", "step7"],
            key="fb_step"
        )
    with fc3:
        filter_verdict = st.selectbox("Verdict", ["All", "correct", "wrong", "partial"], key="fb_verdict")

    rows = db.list_feedback(
        doc_id=filter_doc,
        step=None if filter_step == "All" else filter_step,
        verdict=None if filter_verdict == "All" else filter_verdict,
    )

    # Export
    col1, col2 = st.columns([1, 3])
    with col1:
        if rows:
            csv_data = _to_csv(rows, doc_map)
            st.download_button(
                "📥 Export to CSV",
                data=csv_data,
                file_name="vet_playground_feedback.csv",
                mime="text/csv",
                key="fb_export",
            )

    st.divider()

    # Summary
    total = len(rows)
    if total == 0:
        st.info("No feedback entries match the filter. Run the pipeline and give feedback on the Test page.")
        return

    correct = sum(1 for r in rows if r["verdict"] == "correct")
    wrong = sum(1 for r in rows if r["verdict"] == "wrong")
    partial = sum(1 for r in rows if r["verdict"] == "partial")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total items", total)
    s2.metric("✅ Correct", f"{correct} ({correct*100//total}%)" if total else "0")
    s3.metric("❌ Wrong", f"{wrong} ({wrong*100//total}%)" if total else "0")
    s4.metric("🤔 Partial", f"{partial} ({partial*100//total}%)" if total else "0")

    # Top reasons
    reasons = {}
    for r in rows:
        if r.get("reason"):
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    if reasons:
        top = sorted(reasons.items(), key=lambda x: x[1], reverse=True)[:5]
        st.markdown("**Top reasons for non-correct verdicts:**")
        for reason, count in top:
            st.markdown(f"- `{reason}` ({count})")

    st.divider()

    # Entries
    st.markdown(f"**{total} entries**")
    for r in rows[:100]:
        doc_name = doc_map.get(r.get("document_id", ""), r.get("document_id", "?"))
        verdict_icon = VERDICT_ICONS.get(r.get("verdict", ""), "⬜")
        reason_str = f" · `{r['reason']}`" if r.get("reason") else ""

        with st.container():
            st.markdown(
                f"{verdict_icon} **{r.get('step_name','?').upper()}** · {doc_name} · "
                f"{r.get('timestamp','')[:16]}{reason_str}"
            )
            if r.get("item_name"):
                st.caption(f"Item: {r['item_name'][:80]}")
            if r.get("note"):
                st.caption(f"Note: {r['note']}")
            st.divider()

    if total > 100:
        st.caption(f"Showing first 100 of {total} entries. Export CSV for all.")


def _to_csv(rows, doc_map) -> bytes:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=[
        "timestamp", "document_name", "document_id", "step_name",
        "item_id", "item_name", "verdict", "reason", "note", "feedback_scope"
    ])
    writer.writeheader()
    for r in rows:
        writer.writerow({
            "timestamp": r.get("timestamp", ""),
            "document_name": doc_map.get(r.get("document_id", ""), ""),
            "document_id": r.get("document_id", ""),
            "step_name": r.get("step_name", ""),
            "item_id": r.get("item_id", ""),
            "item_name": r.get("item_name", ""),
            "verdict": r.get("verdict", ""),
            "reason": r.get("reason", ""),
            "note": r.get("note", ""),
            "feedback_scope": r.get("feedback_scope", ""),
        })
    return output.getvalue().encode("utf-8")
