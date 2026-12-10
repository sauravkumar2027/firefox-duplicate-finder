"""Streamlit demo for searching historical Firefox bug reports."""

from bisect import bisect_left
import os
import shutil
import tempfile
from zipfile import ZipFile
from pathlib import Path

import streamlit as st

from prepare_data import DATA
from search import SearchIndex, load_data, load_model, rank, report_text


@st.cache_resource
def load_search(data_dir):
    payload, digest = load_data(data_dir / "firefox.json")
    reports = payload["reports"]
    semantic = (data_dir / "index" / "semantic.npz").exists()
    index = SearchIndex(data_dir / "index", digest, semantic=semantic)
    timestamps = [report["created"] for report in reports]
    positions = {report["id"]: i for i, report in enumerate(reports)}
    sample = next((report for report in reversed(reports)
                   if any(target in positions and timestamps[positions[target]] < report["created"]
                          for target in payload["links"].get(report["id"], []))), None)
    return reports, timestamps, index, sample


@st.cache_resource
def semantic_model():
    return load_model()


def fill_sample(sample):
    st.session_state.title = sample["title"]
    st.session_state.description = sample["description"]


@st.cache_resource
def bundled_data():
    with tempfile.TemporaryFile() as archive:
        for part in sorted(DATA.parent.glob("index-bundle-*.part")):
            with part.open("rb") as source:
                shutil.copyfileobj(source, archive)
        with ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as directory:
            for name in ("firefox.json", "index/keyword.joblib", "index/semantic.npz"):
                bundle.extract(name, directory)
            return load_search(Path(directory))


st.set_page_config(page_title="Firefox Duplicate Finder")
st.title("Firefox Duplicate Finder")
data_dir = Path(os.environ.get("FIREFOX_FINDER_DATA", DATA))
try:
    if data_dir == DATA and not (data_dir / "firefox.json").exists() and (DATA.parent / "index-bundle-00.part").exists():
        reports, timestamps, index, sample = bundled_data()
    else:
        reports, timestamps, index, sample = load_search(data_dir)
except FileNotFoundError:
    st.error("Run prepare_data.py and search.py before starting the app.")
    st.stop()

st.caption(f"Search {len(reports):,} historical Firefox bug reports for possible duplicates.")
if sample:
    st.button("Load a historical example", on_click=fill_sample, args=(sample,))

methods = ["TF-IDF"]
if index.embeddings is not None:
    methods = ["MiniLM", "TF-IDF"]
with st.form("search"):
    title = st.text_input("Bug title", key="title")
    description = st.text_area("Description", key="description", height=150)
    method = st.selectbox("Search method", methods)
    submitted = st.form_submit_button("Find similar reports", type="primary")

if submitted:
    if not (title.strip() or description.strip()):
        st.warning("Enter a bug title or description.")
        st.stop()
    text = report_text({"title": title, "description": description})
    end = len(reports)
    if sample and title == sample["title"] and description == sample["description"]:
        end = bisect_left(timestamps, sample["created"])
        st.caption(f"Showing reports available when bug #{sample['id']} was filed.")

    if method == "MiniLM":
        vector = semantic_model().encode(text, normalize_embeddings=True)
        scores = index.semantic_scores(vector, end)
    else:
        vector = index.vectorizer.transform([text])
        scores = index.keyword_scores(vector, end)
    positions = rank(scores, positive_only=method == "TF-IDF")
    if not len(positions):
        st.info("No matching reports found.")
        st.stop()

    for position in positions:
        report = reports[position]
        issue_id = report["id"]
        with st.container(border=True):
            st.link_button(f"Bugzilla #{issue_id}", f"https://bugzilla.mozilla.org/show_bug.cgi?id={issue_id}")
            st.text(report["title"])
            st.caption(f"Filed {report['created'][:10]} · Similarity {scores[position]:.3f}")
            snippet = " ".join(report["description"].split())
            if snippet:
                st.text(snippet[:300] + ("…" if len(snippet) > 300 else ""))
