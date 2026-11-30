"""Demo UI.   uv run streamlit run app/streamlit_app.py   (needs the API running)

The UI only talks to the API over HTTP, the same way any other client would.
"""

import json

import httpx
import streamlit as st

from bns_rag.config import settings

st.set_page_config(page_title="BNS RAG", page_icon="⚖️")
st.title("Ask India's new criminal laws")
st.caption("Bharatiya Nyaya Sanhita · Nagarik Suraksha Sanhita · Sakshya Adhiniyam (2023)")

headers = {"X-API-Key": settings.api_key.get_secret_value()} if settings.api_key else {}
question = st.text_input(
    "Your question", placeholder="What is the punishment for snatching?", max_chars=500
)

if question:
    done: dict = {}

    def tokens():
        with httpx.stream(
            "POST",
            f"{settings.api_url}/ask/stream",
            json={"question": question},
            headers=headers,
            timeout=120,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if ev["type"] == "token":
                    yield ev["text"]
                else:
                    done.update(ev["answer"])

    try:
        st.write_stream(tokens())
    except httpx.HTTPError as e:
        st.error(f"API not reachable at {settings.api_url}: {e}")
        st.stop()

    if done.get("bad_citations"):
        st.warning("Some citations were not among the retrieved sections.")
    if done.get("sources"):
        st.subheader("Sources")
        for s in done["sources"]:
            old = f" (formerly {', '.join(s['old_sections'])})" if s["old_sections"] else ""
            with st.expander(f"{s['ref']}: {s['title']}{old}"):
                st.write(s["excerpt"] + "…")
    st.caption(done.get("disclaimer", ""))
