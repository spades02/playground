import streamlit as st
import db
from ingestion import process_upload, fetch_url

LANGUAGES = ["NL", "EN", "Mixed"]
SCORE_REASONS = {
    "skills-primary": "🟢 Skills-primary — high VET signal, above trend signal",
    "skills-supportive": "🔵 Skills-supportive — moderate VET signal",
    "trend-primary": "🟠 Trend-primary — high trend signal, above VET signal",
    "general": "⚪ General — balanced or low signals",
}


def render_library():
    st.subheader("Document Library")

    with st.expander("➕ Add New Document", expanded=False):
        _render_add_form()

    st.divider()

    docs = db.list_documents()
    if not docs:
        st.info("No documents yet. Add one above to get started.")
        return

    sort_opts = {"Last added": "added_at", "Name": "name", "Publisher": "publisher"}
    sort_by = st.selectbox("Sort by", list(sort_opts.keys()), key="lib_sort")

    docs = sorted(docs, key=lambda d: d.get(sort_opts[sort_by], ""), reverse=True)

    st.markdown(f"**{len(docs)} document{'s' if len(docs) != 1 else ''}**")

    for doc in docs:
        _render_doc_card(doc)


def _render_add_form():
    src_type = st.radio("Source", ["Upload file", "URL"], horizontal=True, key="add_src")

    content_text, content_type, content_original, url_val = "", "text", None, ""

    if src_type == "Upload file":
        uploaded = st.file_uploader(
            "Choose file (.pdf, .html, .txt)",
            type=["pdf", "html", "htm", "txt"],
            key="add_file",
        )
        if uploaded:
            raw = uploaded.read()
            with st.spinner("Extracting text..."):
                try:
                    content_text, content_type = process_upload(uploaded.name, raw)
                    content_original = raw
                    st.success(f"Extracted {len(content_text):,} characters ({content_type})")
                    with st.expander("Preview (first 500 chars)"):
                        st.text(content_text[:500])
                except Exception as e:
                    st.error(f"Extraction failed: {e}")
    else:
        url_val = st.text_input("URL", placeholder="https://...", key="add_url")
        if url_val and st.button("Fetch", key="fetch_btn"):
            with st.spinner("Fetching URL..."):
                try:
                    content_text, content_type = fetch_url(url_val)
                    st.session_state["fetched_text"] = content_text
                    st.session_state["fetched_type"] = content_type
                    st.success(f"Fetched {len(content_text):,} characters ({content_type})")
                    with st.expander("Preview (first 500 chars)"):
                        st.text(content_text[:500])
                except Exception as e:
                    st.error(f"Fetch failed: {e}")
        if "fetched_text" in st.session_state and url_val:
            content_text = st.session_state.get("fetched_text", "")
            content_type = st.session_state.get("fetched_type", "html")

    st.markdown("**Document metadata**")
    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Document name *", key="add_name")
        publisher = st.text_input("Publisher *", key="add_publisher")
        pub_date = st.text_input("Publication date (YYYY-MM)", key="add_date", placeholder="2026-01")
    with c2:
        language = st.selectbox("Language", LANGUAGES, key="add_lang")

    st.markdown("**Dimension scores** (0–10, from scoring step upstream)")
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        sr = st.number_input("Sector relevance", 0.0, 10.0, 7.0, 0.5, key="add_sr")
    with sc2:
        ts = st.number_input("Trend signal", 0.0, 10.0, 7.0, 0.5, key="add_ts")
    with sc3:
        vs = st.number_input("VET signal", 0.0, 10.0, 7.0, 0.5, key="add_vs")
    with sc4:
        sc = st.number_input("Source credibility", 0.0, 10.0, 8.0, 0.5, key="add_sc")

    tag = db.derive_tag(sr, ts, vs)
    st.markdown(f"**Derived tag:** {SCORE_REASONS.get(tag, tag)}")

    c_save, c_test = st.columns([1, 1])
    with c_save:
        if st.button("💾 Save to library", key="save_btn", type="primary"):
            if not name or not publisher:
                st.error("Name and Publisher are required.")
            elif not content_text:
                st.error("No content — upload a file or fetch a URL first.")
            else:
                doc_id = db.add_document(
                    name=name, publisher=publisher,
                    content_text=content_text, language=language,
                    url=url_val, publication_date=pub_date,
                    sector_relevance=sr, trend_signal=ts,
                    vet_signal=vs, source_credibility=sc,
                    content_type=content_type, source_type=src_type.split()[0].lower(),
                    content_original=content_original,
                )
                st.success(f"Saved as `{doc_id}`")
                for k in ["fetched_text", "fetched_type"]:
                    st.session_state.pop(k, None)
                st.rerun()

    with c_test:
        if st.button("🚀 Save & Test", key="save_test_btn"):
            if not name or not publisher:
                st.error("Name and Publisher are required.")
            elif not content_text:
                st.error("No content — upload a file or fetch a URL first.")
            else:
                doc_id = db.add_document(
                    name=name, publisher=publisher,
                    content_text=content_text, language=language,
                    url=url_val, publication_date=pub_date,
                    sector_relevance=sr, trend_signal=ts,
                    vet_signal=vs, source_credibility=sc,
                    content_type=content_type, source_type="upload",
                    content_original=content_original,
                )
                st.session_state["test_doc_id"] = doc_id
                for k in ["fetched_text", "fetched_type"]:
                    st.session_state.pop(k, None)
                st.success("Saved! Switch to the Test tab.")
                st.rerun()


def _render_doc_card(doc: dict):
    tag = doc.get("derived_tag", "general")
    tag_colors = {
        "skills-primary": "#2d8a4e",
        "skills-supportive": "#1565c0",
        "trend-primary": "#e65100",
        "general": "#757575",
    }
    color = tag_colors.get(tag, "#757575")

    with st.container():
        c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
        with c1:
            st.markdown(
                f"**{doc['name']}** &nbsp;"
                f'<span style="background:{color};color:white;padding:2px 8px;border-radius:10px;font-size:11px">{tag}</span>',
                unsafe_allow_html=True,
            )
            scores = (f"SR:{doc.get('sector_relevance',0):.0f} "
                      f"TS:{doc.get('trend_signal',0):.0f} "
                      f"VS:{doc.get('vet_signal',0):.0f} "
                      f"SC:{doc.get('source_credibility',0):.0f}")
            st.caption(
                f"📰 {doc.get('publisher', '—')} · {doc.get('language','?')} · "
                f"{scores} · Added {doc.get('added_at','')[:10]}"
            )
        with c2:
            if st.button("🔬 Run", key=f"run_{doc['document_id']}"):
                st.session_state["test_doc_id"] = doc["document_id"]
                st.rerun()
        with c3:
            if st.button("✏️ Edit", key=f"edit_{doc['document_id']}"):
                st.session_state[f"editing_{doc['document_id']}"] = True
                st.rerun()
        with c4:
            if st.button("🗑️", key=f"del_{doc['document_id']}"):
                st.session_state[f"confirm_del_{doc['document_id']}"] = True

        if st.session_state.get(f"confirm_del_{doc['document_id']}"):
            st.warning(f"Delete **{doc['name']}**? This cannot be undone.")
            c_y, c_n = st.columns(2)
            with c_y:
                if st.button("Yes, delete", key=f"yes_del_{doc['document_id']}", type="primary"):
                    db.delete_document(doc["document_id"])
                    st.session_state.pop(f"confirm_del_{doc['document_id']}", None)
                    st.rerun()
            with c_n:
                if st.button("Cancel", key=f"no_del_{doc['document_id']}"):
                    st.session_state.pop(f"confirm_del_{doc['document_id']}", None)
                    st.rerun()

        if st.session_state.get(f"editing_{doc['document_id']}"):
            with st.form(key=f"form_edit_{doc['document_id']}"):
                st.markdown("**Edit metadata**")
                new_name = st.text_input("Name", value=doc.get("name", ""), key=f"e_name_{doc['document_id']}")
                new_pub = st.text_input("Publisher", value=doc.get("publisher", ""), key=f"e_pub_{doc['document_id']}")
                e_c1, e_c2, e_c3, e_c4 = st.columns(4)
                with e_c1:
                    new_sr = st.number_input("SR", 0.0, 10.0, float(doc.get("sector_relevance", 7)), key=f"e_sr_{doc['document_id']}")
                with e_c2:
                    new_ts = st.number_input("TS", 0.0, 10.0, float(doc.get("trend_signal", 7)), key=f"e_ts_{doc['document_id']}")
                with e_c3:
                    new_vs = st.number_input("VS", 0.0, 10.0, float(doc.get("vet_signal", 7)), key=f"e_vs_{doc['document_id']}")
                with e_c4:
                    new_sc = st.number_input("SC", 0.0, 10.0, float(doc.get("source_credibility", 8)), key=f"e_sc_{doc['document_id']}")
                submitted = st.form_submit_button("Save changes")
                if submitted:
                    new_tag = db.derive_tag(new_sr, new_ts, new_vs)
                    db.update_document(
                        doc["document_id"],
                        name=new_name, publisher=new_pub,
                        sector_relevance=new_sr, trend_signal=new_ts,
                        vet_signal=new_vs, source_credibility=new_sc,
                        derived_tag=new_tag,
                    )
                    st.session_state.pop(f"editing_{doc['document_id']}", None)
                    st.rerun()

        st.divider()
