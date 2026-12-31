"""Streamlit front end for OpenModel Finder."""

from concurrent.futures import Future, ThreadPoolExecutor
from html import escape
import logging
import re
from threading import BoundedSemaphore
from time import monotonic

import httpx
import streamlit as st
from huggingface_hub import set_client_factory

from search_engine import (
    CATALOG_PATH, DATASET_PATH, DATA_FORMATS, FORMATS, HUBS, SECTORS, Filters, Match, Model, Query, SearchIndex,
    lookup_sources, hub_lookup, interpret, load_catalog,
)

LOGGER = logging.getLogger(__name__)
EXAMPLES = {
    "Read scanned labels": "Read part numbers off boxes on a conveyor belt using an edge camera",
    "Transcribe meetings": "Turn meeting recordings into text on my laptop",
    "Forecast demand": "Forecast future demand from weekly sales history",
    "Build a 3D mesh": "Create a 3D mesh from a product photo",
    "Search my documents": "Build semantic search for a folder of documents",
}
LIVE_WINDOW = 3.0

STYLES = """
<style>
[data-testid="stAppViewContainer"] {
    background-color: #F4F0E5;
    background-image: radial-gradient(#D5CEBE 1.15px, transparent 1.15px);
    background-size: 16px 16px;
    color: #161819;
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"] {
    max-width: 1120px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}
[data-testid="stSidebar"] {
    background-color: #EAE6DA;
    border-right: 2px solid #161819;
}

/* Top bar */
.mc-topbar {
    background: #33454D;
    border: 2px solid #161819;
    box-shadow: 4px 4px 0 #161819;
    padding: 0.75rem 1.25rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
}
.mc-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    color: #FFFFFF;
    font-weight: 800;
    font-size: 1.15rem;
    letter-spacing: -0.015em;
}
.mc-logo {
    width: 28px;
    height: 28px;
    background: #D0B85A;
    border: 2px solid #161819;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.mc-tagline {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    color: #DCE2E4;
    text-transform: uppercase;
}

/* Centered hero + search layout */
.mc-landing-hero {
    text-align: center;
    max-width: 760px;
    margin: 0.75rem auto 1.25rem;
}
.mc-badge {
    display: inline-block;
    background: #161819;
    color: #FFFFFF;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    padding: 0.4rem 0.85rem;
    text-transform: uppercase;
    margin-bottom: 0.85rem;
}
.mc-hero {
    background: #CFB75B;
    border: 2px solid #161819;
    box-shadow: 5px 5px 0 #161819;
    padding: 1.35rem 1.75rem;
    transform: rotate(-0.8deg);
    margin: 0 auto 1rem;
}
.mc-hero h1 {
    font-size: clamp(2rem, 5vw, 3.4rem);
    font-weight: 900;
    line-height: 1.0;
    letter-spacing: -0.035em;
    color: #2D4048;
    margin: 0;
    padding: 0;
}
.mc-subtitle {
    background: #33454D;
    border: 2px solid #161819;
    box-shadow: 4px 4px 0 #161819;
    padding: 0.8rem 1.15rem;
    color: #F8F6F0;
    font-size: 0.94rem;
    line-height: 1.45;
    margin: 0 auto;
}
.mc-steps {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    max-width: 760px;
    margin: 1.15rem auto 0;
}
@media (max-width: 720px) {
    .mc-steps {grid-template-columns: 1fr;}
}
.mc-step {
    border: 2px solid #161819;
    box-shadow: 4px 4px 0 #161819;
    padding: 0.75rem 0.95rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #243C5A;
    text-transform: uppercase;
    text-align: center;
}
.mc-step-1 {background: #AFC0A4;}
.mc-step-2 {background: #D0B85A;}
.mc-step-3 {background: #C7968B;}

/* Section cards */
.st-key-section_search {
    background: #FCFBF7;
    border: 2px solid #161819;
    box-shadow: 5px 5px 0 #161819;
    padding: 1.45rem 1.75rem;
    max-width: 760px;
    margin: 0 auto 1.5rem;
}
.st-key-section_results {
    background: #FCFBF7;
    border: 2px solid #161819;
    box-shadow: 5px 5px 0 #161819;
    padding: 1.6rem 1.85rem;
    margin-bottom: 1.85rem;
}
.mc-sec-title {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #161819;
    margin: 0 0 0.25rem;
}
.mc-sec-sub {
    font-size: 0.9rem;
    color: #6B665C;
    margin-bottom: 1rem;
}

/* Search bar & example buttons */
.st-key-finder_search [data-testid="stForm"] {border: 0; padding: 0;}
.st-key-finder_search input {
    min-height: 2.95rem;
    background: #EFECE3;
    color: #161819;
}
.st-key-finder_search [data-baseweb="input"] {
    border: 2px solid #161819;
    border-radius: 0;
    background: #EFECE3;
}
.st-key-finder_search [data-testid="stFormSubmitButton"] button {
    background: #33454D;
    color: #FFFFFF;
    border: 2px solid #161819;
    border-radius: 0;
    min-height: 3.1rem;
    box-shadow: 3px 3px 0 #161819;
    font-weight: 700;
}
.st-key-finder_search [data-testid="stFormSubmitButton"] button:hover {
    background: #25333A;
    color: #FFFFFF;
}
.st-key-examples button {
    border: 1.5px solid #161819;
    border-radius: 0;
    background: #EFECE3;
    color: #161819;
    box-shadow: 2px 2px 0 #161819;
    min-height: 2.35rem;
    font-weight: 600;
}
.st-key-examples button:hover {
    background: #D0B85A;
}

/* KPI summary strip */
.mc-kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 0.85rem;
}
@media (max-width: 720px) {
    .mc-kpis {grid-template-columns: repeat(2, minmax(0, 1fr));}
}
.mc-kpi {
    border: 2px solid #161819;
    box-shadow: 4px 4px 0 #161819;
    padding: 0.9rem 1rem;
    background: #EAE6DA;
}
.mc-kpi-highlight {
    background: #D0B85A;
}
.mc-kpi-label {
    font-size: 0.78rem;
    color: #3E3A33;
    margin-bottom: 0.35rem;
    font-weight: 600;
}
.mc-kpi-value {
    font-size: 1.65rem;
    font-weight: 900;
    letter-spacing: -0.02em;
    color: #161819;
    line-height: 1.1;
}
.mc-bar {
    display: flex;
    height: 18px;
    border: 1.5px solid #161819;
    background: #EFECE3;
    overflow: hidden;
    margin-bottom: 1.1rem;
}
.mc-bar-models {background: #33454D;}
.mc-bar-datasets {background: #D0B85A;}

/* Callout & Result cards */
.mc-callout {
    background: #FFF7DF;
    border-left: 4px solid #161819;
    padding: 0.75rem 1rem;
    color: #7A4E00;
    font-size: 0.88rem;
    margin: 0.5rem 0 1rem;
}
.st-key-model_result_list [class*="st-key-match_"],
.st-key-dataset_result_list [class*="st-key-dataset_"] {
    background: #FCFBF7;
    border: 2px solid #161819;
    border-radius: 0;
    box-shadow: 4px 4px 0 #161819;
    margin-bottom: 0.85rem;
}
.st-key-model_result_list h3,
.st-key-dataset_result_list h3 {
    line-height: 1.2;
    padding: 0;
    overflow-wrap: anywhere;
    font-weight: 800;
}
.st-key-model_result_list [data-testid="stCaptionContainer"] p,
.st-key-dataset_result_list [data-testid="stCaptionContainer"] p {
    color: #5C574D;
}
.st-key-model_result_list [data-testid="stExpander"],
.st-key-dataset_result_list [data-testid="stExpander"] {
    background: #EFECE3;
    border: 1.5px solid #161819;
    border-radius: 0;
}
.mc-score-pill {
    display: inline-block;
    background: #D0B85A;
    border: 1.5px solid #161819;
    padding: 0.25rem 0.6rem;
    font-weight: 800;
    font-size: 0.92rem;
    color: #161819;
}
[data-testid="stLinkButton"] a {
    border: 2px solid #161819 !important;
    border-radius: 0 !important;
    box-shadow: 3px 3px 0 #161819 !important;
    background: #33454D !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
}
[data-testid="stLinkButton"] a:hover {
    background: #25333A !important;
}
/* Lightweight loading animation */
.mc-loader {
    background: #FCFBF7;
    border: 2px solid #161819;
    box-shadow: 5px 5px 0 #161819;
    padding: 1.5rem 1.85rem;
    margin-bottom: 1.85rem;
}
.mc-loader-row {
    display: flex;
    align-items: center;
    gap: 0.9rem;
    margin-bottom: 0.9rem;
}
.mc-spinner {
    width: 22px;
    height: 22px;
    background: #CFB75B;
    border: 2px solid #161819;
    animation: mc-spin 1.1s linear infinite;
    flex-shrink: 0;
}
.mc-loader-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #161819;
}
.mc-loader-sub {
    font-size: 0.85rem;
    color: #6B665C;
}
.mc-loader-track {
    height: 10px;
    background: #EFECE3;
    border: 1.5px solid #161819;
    overflow: hidden;
    position: relative;
}
.mc-loader-fill {
    position: absolute;
    inset: 0 auto 0 0;
    width: 38%;
    background: #33454D;
    animation: mc-slide 1.1s ease-in-out infinite;
}
@keyframes mc-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}
@keyframes mc-slide {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(300%); }
}
button:focus-visible, a:focus-visible, input:focus-visible {
    outline: 3px solid #33454D !important;
    outline-offset: 2px;
}
</style>
"""

TOPBAR_HTML = """
<div class="mc-topbar">
    <div class="mc-brand">
        <span class="mc-logo">
            <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <rect x="8" y="1.5" width="9.2" height="9.2" transform="rotate(45 8 1.5)" stroke="#161819" stroke-width="1.8"/>
                <circle cx="8" cy="8" r="1.6" fill="#161819"/>
            </svg>
        </span>
        <span>OpenModel Finder</span>
    </div>
    <div class="mc-tagline">OPEN-WEIGHT DISCOVERY / MADE CLEAR</div>
</div>
"""

HERO_HTML = """
<div class="mc-landing-hero">
    <div class="mc-badge">AN INTERACTIVE GUIDE TO OPEN MODELS &amp; DATASETS</div>
    <div class="mc-hero">
        <h1>Open models, made findable.</h1>
    </div>
    <div class="mc-subtitle">
        Describe your AI project in plain language to find matching open-weight models and datasets.
    </div>
</div>
"""

STEPS_HTML = """
<div class="mc-steps">
    <div class="mc-step mc-step-1">01 &nbsp; DESCRIBE YOUR PROJECT &nearr;</div>
    <div class="mc-step mc-step-2">02 &nbsp; FILTER RESULTS &nearr;</div>
    <div class="mc-step mc-step-3">03 &nbsp; EXPLORE &amp; DOWNLOAD &nearr;</div>
</div>
"""

LOADER_HTML = """
<div class="mc-loader" role="status" aria-live="polite">
    <div class="mc-loader-row">
        <div class="mc-spinner" aria-hidden="true"></div>
        <div>
            <div class="mc-loader-title">Processing models &amp; datasets&hellip;</div>
            <div class="mc-loader-sub">Matching local catalog and querying live hubs before rendering results.</div>
        </div>
    </div>
    <div class="mc-loader-track"><div class="mc-loader-fill"></div></div>
</div>
"""


@st.cache_data(show_spinner=False)
def cached_catalog(mtime: tuple[int, int]) -> tuple[Model, ...]:
    return load_catalog() + load_catalog(DATASET_PATH)


@st.cache_resource(show_spinner=False)
def cached_index(mtime: tuple[int, int]) -> SearchIndex:
    return SearchIndex(cached_catalog(mtime))


@st.cache_data(ttl=90, max_entries=128, show_spinner=False)
def cached_lookup(pipeline: str, name: str, hubs: tuple[str, ...], kind: str):
    return lookup_sources(pipeline, name, hubs, kind)


@st.cache_resource(show_spinner=False)
def live_workers() -> tuple[ThreadPoolExecutor, BoundedSemaphore]:
    # The worker's network timeouts complement the UI's independent wall-clock deadline.
    set_client_factory(lambda: httpx.Client(
        timeout=httpx.Timeout(2.3, connect=1.5), follow_redirects=True,
    ))
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="openmodel-hub"), BoundedSemaphore(2)


def timed_lookup(lookup: tuple):
    resources, unavailable = cached_lookup(*lookup)
    return monotonic(), resources, unavailable


def schedule_live(lookup: tuple) -> Future | None:
    workers, slots = live_workers()
    if not slots.acquire(blocking=False):
        return None
    try:
        future = workers.submit(timed_lookup, lookup)
    except RuntimeError:
        slots.release()
        raise
    future.add_done_callback(lambda _: slots.release())
    return future


def safe_md(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$:@])", r"\\\1", text)


def submit(text: str | None = None) -> None:
    if text is not None:
        st.session_state.finder_input = text
    query = st.session_state.finder_input.strip()
    if query != st.session_state.get("finder_query", ""):
        st.session_state.pop("finder_live", None)
        if re.search(r"\bdata\s?sets?\b", query, re.I):
            st.session_state.kind_choice = "All" if re.search(r"\bmodels?\b", query, re.I) else "Datasets"
        elif re.search(r"\bmodels?\b", query, re.I):
            st.session_state.kind_choice = "Models"
    st.session_state.finder_query = query


def search_form() -> None:
    with st.container(key="finder_search"), st.form("submit_search", border=False):
        bars = st.columns([5, 1], vertical_alignment="bottom")
        with bars[0]:
            st.text_input(
                "Describe your AI project", key="finder_input", label_visibility="collapsed",
                max_chars=500,
                placeholder="Describe your project… e.g. an offline voice assistant in Python",
            )
        with bars[1]:
            st.form_submit_button("Search", on_click=submit, width="stretch")


def sidebar_filters() -> tuple[Filters, bool]:
    with st.sidebar:
        st.header("Filters")
        choice = st.radio("Resource type", ("All", "Models", "Datasets"), horizontal=True, key="kind_choice")
        kind = {"All": "", "Models": "model", "Datasets": "dataset"}[choice]
        sectors = st.multiselect("AI sectors", (*SECTORS, "Unclassified"))
        hubs = st.multiselect("Sources", HUBS, help="TensorFlow Hub releases are served by Kaggle Models.")
        commercial = st.toggle("Commercial-friendly licenses", help="Apache-2.0, MIT, BSD-2-Clause and BSD-3-Clause.")
        formats = st.multiselect("Model formats", FORMATS, disabled=kind == "dataset")
        dataset_formats = st.multiselect("Dataset formats or modalities", DATA_FORMATS, disabled=kind == "model")
        live = st.toggle("Include live multi-hub search", value=True, help=(
            "Queries Hugging Face (models & datasets), Kaggle (models & datasets), Ollama Library, and Civitai concurrently (3s cap). "
            "Local results appear first and remain available during a timeout."
        ))
    return Filters(tuple(sectors), None, False, commercial, tuple(formats), tuple(hubs), kind, tuple(dataset_formats)), live


def result_card(match: Match, rank: int) -> None:
    model = match.model
    with st.container(border=True, key=f"match_{rank}"):
        title, score = st.columns([5, 1])
        with title:
            st.subheader(f"{rank} · {safe_md(model.name)}", anchor=False)
            st.caption(safe_md(f"{model.id} · {model.hub} · {model.sector} · {model.license}"))
        with score:
            label = f"{match.score}%" if match.score else "Catalog"
            st.html(f'<div style="text-align:right;"><span class="mc-score-pill">{escape(label)}</span></div>')
        st.markdown(safe_md(model.description))
        st.markdown(safe_md(match.reason))
        hardware = (
            "Hardware unverified" if model.min_vram_gb is None
            else f"≈ {model.min_vram_gb:g} GB VRAM estimate"
        )
        if model.cpu_friendly:
            hardware = f"CPU option · {hardware}"
        formats = ", ".join(model.formats) or "Formats unverified"
        source = "Live result" if model.live else "Curated catalog"
        st.caption(safe_md(f"{hardware} · {formats} · {source}"))
        st.link_button(f"Open on {model.hub}", model.url)
        with st.expander("Quickstart"):
            if model.hardware_note:
                st.caption(safe_md(model.hardware_note))
            if model.gated:
                st.info("Request or accept access on the model page, then run `hf auth login`.")
            if model.download:
                st.code(model.download, language="bash")
            else:
                st.caption("Open the source page and select a version to download.")
            st.caption("Download the model files into your Hub cache. Follow the model card for the matching inference runtime.")


def dataset_card(match: Match, rank: int) -> None:
    ds = match.model
    with st.container(border=True, key=f"dataset_{rank}"):
        title, badge = st.columns([5, 1])
        with title:
            st.subheader(f"{rank} · {safe_md(ds.name)}", anchor=False)
            st.caption(safe_md(f"{ds.id} · {ds.hub} · {ds.sector} · {ds.license}"))
        with badge:
            label = f"{match.score}%" if match.score else "Dataset"
            st.html(f'<div style="text-align:right;"><span class="mc-score-pill">{escape(label)}</span></div>')
        st.markdown(safe_md(ds.description))
        st.caption(safe_md(match.reason + (" · " + ", ".join(ds.formats) if ds.formats else "")))
        st.link_button(f"Open dataset on {ds.hub}", ds.url)
        with st.expander("Download"):
            if ds.gated:
                st.info("Accept dataset terms on the hub page first.")
            st.code(ds.download, language="bash")


def render_results(matches: list[Match], query: Query, semantic: bool, filters: Filters,
                   notice: str = "", pending: bool = False) -> None:
    models = [m for m in matches if m.model.kind == "model"]
    datasets = [m for m in matches if m.model.kind == "dataset"]
    with st.container(key="section_results"):
        st.html('<div class="mc-sec-title">02 / Your results picture</div>')
        signals = tuple(dict.fromkeys((*query.tasks, *query.repo_ids, *query.terms)))[:8]
        mode = "Hybrid" if semantic else "Keyword"
        if signals:
            st.caption(safe_md("Detected signals · " + " · ".join(signals)))

        if pending:
            st.caption("Searching live sources…")
        elif notice:
            st.caption(notice)

        total = len(models) + len(datasets)
        model_pct = round(len(models) / total * 100) if total else 0
        dataset_pct = 100 - model_pct if total else 0
        st.html(f"""
        <div class="mc-kpis">
            <div class="mc-kpi mc-kpi-highlight">
                <div class="mc-kpi-label">Total matches</div>
                <div class="mc-kpi-value">{total}</div>
            </div>
            <div class="mc-kpi">
                <div class="mc-kpi-label">Open models</div>
                <div class="mc-kpi-value">{len(models)}</div>
            </div>
            <div class="mc-kpi">
                <div class="mc-kpi-label">Datasets</div>
                <div class="mc-kpi-value">{len(datasets)}</div>
            </div>
            <div class="mc-kpi">
                <div class="mc-kpi-label">Search mode</div>
                <div class="mc-kpi-value">{mode}</div>
            </div>
        </div>
        <div class="mc-bar" title="Models vs Datasets">
            <div class="mc-bar-models" style="width:{model_pct}%;"></div>
            <div class="mc-bar-datasets" style="width:{dataset_pct}%;"></div>
        </div>
        """)

        if filters.kind:
            targets = [(st.container(), matches, filters.kind)]
        else:
            model_tab, dataset_tab = st.tabs([f"Models ({len(models)})", f"Datasets ({len(datasets)})"])
            targets = [(model_tab, models, "model"), (dataset_tab, datasets, "dataset")]
        for host, group, kind in targets:
            with host, st.container(key=f"{kind}_result_list"):
                if not group and not pending:
                    st.info(f"No {kind}s matched. Try a different task or relax the filters.")
                for rank, match in enumerate(group, 1):
                    if kind == "dataset":
                        dataset_card(match, rank)
                    else:
                        result_card(match, rank)


def search_results(index: SearchIndex, query: Query, filters: Filters, live: bool,
                   loader: st.delta_generator.DeltaGenerator | None = None) -> None:
    pipeline, name, _ = hub_lookup(query, index)
    lookup = (pipeline, name, filters.hubs, filters.kind)
    semantic = index.encoder is not None
    if not live or not (pipeline or name):
        st.session_state.pop("finder_live", None)
        matches = index.search(query, filters)
        if loader is not None:
            loader.empty()
        render_results(matches, query, semantic, filters)
        return
    state = st.session_state.get("finder_live")
    if state is None or state.get("lookup") != lookup:
        deadline = monotonic() + LIVE_WINDOW
        future = schedule_live(lookup)
        state = {"lookup": lookup, "future": future, "deadline": deadline}
        st.session_state.finder_live = state
        if future is None:
            state["notice"] = "Live search is busy. Showing catalog matches."
    if "notice" not in state:
        future = state["future"]
        remaining = max(0.0, state["deadline"] - monotonic())
        try:
            finished_at, resources, unavailable = future.result(timeout=remaining)
            if finished_at <= state["deadline"]:
                state["resources"] = resources
                state["notice"] = ("Some lookups unavailable · " + ", ".join(unavailable)
                                   if unavailable else "Live search complete.")
            else:
                state["notice"] = "Live search exceeded three seconds. Showing catalog matches."
        except TimeoutError:
            state["notice"] = "Live search exceeded three seconds. Showing catalog matches."
        except (httpx.HTTPError, OSError, RuntimeError, ValueError):
            state["notice"] = "Live sources unavailable. Showing catalog matches."
    matches = index.search(query, filters, state.get("resources", ()))
    if loader is not None:
        loader.empty()
    render_results(matches, query, semantic, filters, notice=state["notice"])


def main() -> None:
    st.set_page_config(page_title="OpenModel Finder", layout="wide", initial_sidebar_state="auto")
    st.html(STYLES)
    st.html(TOPBAR_HTML)
    query = st.session_state.get("finder_query", "")
    if not query:
        st.html(HERO_HTML)
        with st.container(key="section_search"):
            st.html(
                '<div class="mc-sec-title" style="text-align:center;">01 / Start with your project</div>'
                '<div class="mc-sec-sub" style="text-align:center;">Type what you want to build or pick an example below.</div>'
            )
            search_form()
            with st.container(key="examples"):
                st.caption("Try an example")
                with st.container(horizontal=True):
                    for label, example in EXAMPLES.items():
                        st.button(label, on_click=submit, args=(example,))
        st.html(STEPS_HTML)
        return

    with st.container(key="section_search"):
        st.html(
            '<div class="mc-sec-title">01 / Start with your project</div>'
            '<div class="mc-sec-sub">Refine your query below or adjust sector, license, and format filters in the sidebar.</div>'
        )
        search_form()
    filters, live = sidebar_filters()
    loader = st.empty()
    loader.html(LOADER_HTML)
    try:
        index = cached_index((CATALOG_PATH.stat().st_mtime_ns, DATASET_PATH.stat().st_mtime_ns))
    except (OSError, ValueError, TypeError) as error:
        loader.empty()
        LOGGER.error("Could not read catalog: %s", error)
        st.error("The local catalog could not be read. Check the model and dataset catalogs and reload the app.")
        return
    search_results(index, interpret(query), filters, live, loader=loader)


if __name__ == "__main__":
    main()
