"""CPU multi-hub NLP retrieval, query interpretation, and optional live hub enrichment."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import json
import logging
import math
import re
from dataclasses import dataclass, replace
from difflib import get_close_matches
from functools import lru_cache
import os
import sys
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Iterable

import httpx
import numpy as np
from huggingface_hub import HfApi, try_to_load_from_cache
from rank_bm25 import BM25Okapi

LOGGER = logging.getLogger(__name__)
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
CATALOG_PATH = Path(__file__).with_name("models_catalog.json")
SECTORS = (
    "LLMs & Reasoning", "Code", "Computer Vision", "Audio & Speech",
    "Image, Video & 3D", "Robotics & Embodied AI", "Science & Bio",
    "Time-Series & Tabular", "Embeddings & RAG",
)
FORMATS = ("GGUF", "ONNX", "SafeTensors", "PyTorch", "TensorFlow")
DATA_FORMATS = ("Parquet", "CSV", "JSON", "Audio", "Image")
DATASET_PATH = CATALOG_PATH.with_name("datasets_catalog.json")
HUBS = (
    "Hugging Face", "Kaggle", "TensorFlow Hub", "Ollama Library",
    "Civitai", "NVIDIA NGC", "ModelScope", "PyTorch Hub", "ONNX Model Zoo",
    
)
COMMERCIAL_LICENSES = frozenset({"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause"})
REPO_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", re.ASCII)
REVISION = re.compile(r"[a-f0-9]{40}")
TOKEN = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
STOP_WORDS = frozenset(
    "a able about actually after all also am an and any app application are as at be "
    "because been before being best better build building built but by can could create "
    "creating develop developing developer do does doing easy etc feature find for from "
    "get getting give good great has have having help helping helps how i if in into is "
    "it its just like looking make making me model models my need needed needs new nice "
    "dataset datasets list training pretrained trained collection corpus corpora available downloadable download of on one only or our out over people pipeline platform please project put really "
    "recommend search should show simple solution some someone something such system "
    "take takes taking tell that the their them then there these they thing things this "
    "those through to tool trying use used user users using very want wanting was way we "
    "web well what when where which while who why will with within work working works "
    "workflow would you your".split()
)
HARDWARE_TERMS = frozenset(
    {"cpu", "gpu", "vram", "ram", "laptop", "memory", "only", "gb", "without", "not", "no", "avoid"}
)
GENERIC_TERMS = frozenset({"text", "image", "audio", "data", "video", "file", "runs"})

# Domain synonym expansion (classical NLP thesaurus, zero LLM).
SYNONYMS: dict[str, tuple[str, ...]] = {
    "voice": ("speech", "audio", "spoken"),
    "spoken": ("speech", "audio", "voice"),
    "meeting": ("speech", "transcription", "diarization"),
    "transcribe": ("speech", "recognition", "asr", "transcription"),
    "transcription": ("speech", "recognition", "asr"),
    "photo": ("image", "picture", "vision"),
    "picture": ("image", "photo", "vision"),
    "camera": ("image", "vision", "detection"),
    "crack": ("defect", "anomaly", "inspection", "detection"),
    "defect": ("anomaly", "inspection", "detection"),
    "invoice": ("ocr", "document", "receipt", "text"),
    "receipt": ("ocr", "document", "invoice"),
    "scan": ("ocr", "document", "image"),
    "scanned": ("ocr", "document", "image"),
    "bot": ("chatbot", "chat", "assistant", "llm"),
    "assistant": ("chatbot", "chat", "instruct", "llm"),
    "coding": ("code", "programming", "python", "autocomplete"),
    "programming": ("code", "coding", "python"),
    "mesh": ("3d", "reconstruction", "geometry"),
    "medical": ("healthcare", "clinical", "monai", "mri", "radiology"),
    "healthcare": ("medical", "clinical", "monai", "bio"),
    "weather": ("climate", "forecast", "geospatial", "physics"),
    "climate": ("weather", "geospatial", "forecast"),
    "quantized": ("gguf", "ollama", "4bit", "int4"),
    "local": ("offline", "cpu", "ollama", "gguf", "edge"),
    "offline": ("local", "cpu", "edge", "gguf"),
    "fast": ("lightweight", "small", "mobile", "tiny"),
    "lightweight": ("small", "tiny", "mobile", "edge"),
    "pdf": ("document", "rag", "ocr", "embeddings"),
    "rag": ("embeddings", "retrieval", "vector", "rerank"),
    "search": ("retrieval", "embeddings", "semantic"),
    "lora": ("civitai", "diffusion", "checkpoint", "controlnet"),
    "upscale": ("super", "resolution", "civitai", "image"),
    "container": ("ngc", "nvidia", "enterprise"),
}

# Aliases describe an intent. Task tags are Hugging Face pipeline names where available.
TASKS = {
    "speech recognition": (3, "automatic-speech-recognition", (
        "speech to text", "audio to text", "recordings into text", "transcribe",
        "transcription", "meeting notes from audio", "asr", "subtitles", "voice to text")),
    "text to speech": (3, "text-to-speech", (
        "tts", "speech synthesis", "spoken responses", "read aloud", "narration", "voice synthesis")),
    "speaker diarization": (3, None, ("who spoke when", "speaker turns", "speaker labels")),
    "audio classification": (3, "audio-classification", ("sound classification", "sound events", "audio tagging")),
    "OCR": (2, "image-to-text", (
        "optical character recognition", "read part numbers", "scanned pages",
        "read text from images", "extract text from images", "digitize documents",
        "recognize text", "document text", "read receipts", "read invoices", "scanned labels")),
    "handwriting recognition": (2, "image-to-text", (
        "handwritten text", "handwritten notes", "read handwriting")),
    "object detection": (2, "object-detection", (
        "defect detection", "bounding boxes", "detect objects", "detect defects",
        "count objects", "visual inspection", "detect cracks")),
    "semantic segmentation": (2, "image-segmentation", ("pixel labeling", "scene parsing", "medical segmentation")),
    "promptable segmentation": (2, "mask-generation", ("segment objects", "object masks", "sam")),
    "image classification": (2, "image-classification", ("classify images", "label photos")),
    "image to 3D": (4, "image-to-3d", (
        "3d mesh", "mesh from photo", "photo to 3d", "create a mesh", "3d reconstruction")),
    "text to image": (4, "text-to-image", ("image generation", "generate images", "prompt to image", "diffusion checkpoint")),
    "text to video": (4, "text-to-video", ("video generation", "generate videos")),
    "image to video": (4, "image-to-video", ("animate a photo", "animate photo", "animate a still")),
    "robot manipulation": (5, "robotics", ("robot arm", "pick and place", "grasp objects", "robot policy", "isaac")),
    "protein embeddings": (6, None, ("protein sequence classification", "represent protein sequences", "protein folding")),
    "scientific document retrieval": (6, None, ("search scientific papers", "find research papers", "trending papers")),
    "time series forecasting": (7, "time-series-forecasting", (
        "demand forecast", "forecast sales", "predict sales", "predict future demand",
        "forecasting", "time series", "forecast", "weather forecast")),
    "time series anomaly detection": (7, None, ("sensor anomalies", "detect sensor spikes", "anomaly detection")),
    "tabular classification": (7, "tabular-classification", (
        "classify csv", "classify rows", "tabular data classification", "churn prediction")),
    "tabular regression": (7, "tabular-regression", ("predict a numeric column", "tabular prediction")),
    "text embeddings": (8, "sentence-similarity", (
        "embeddings", "vector search", "semantic search", "rag", "search my documents")),
    "document reranking": (8, "text-ranking", ("rerank results", "cross encoder", "rerank passages")),
    "code completion": (1, None, ("autocomplete code", "complete code", "ide autocomplete")),
    "code generation": (1, None, ("generate code", "write python", "coding assistant", "code assistant")),
    "chat": (0, "text-generation", ("chatbot", "chat bot", "llm", "language model", "offline chat")),
    "math reasoning": (0, "text-generation", ("solve math", "math problems", "reasoning model")),
}
PIPELINE_SECTORS = {
    tag: SECTORS[sector] for sector, tag, _ in TASKS.values() if tag is not None
}
PIPELINE_SECTORS.update({
    "feature-extraction": SECTORS[8], "visual-question-answering": SECTORS[2],
    "image-feature-extraction": SECTORS[2], "any-to-any": SECTORS[0],
    "image-to-image": SECTORS[4], "text-to-3d": SECTORS[4],
})


def stem(word: str) -> str:
    """Lightweight morphological stemmer for English technical terms."""
    if len(word) <= 3:
        return word
    for suffix in ("ation", "tions", "ing", "ied", "ies", "ment", "ness", "ers", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            if suffix in ("ied", "ies"):
                return base + "y"
            return base
    return word


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.casefold())


def stemmed_tokens(text: str) -> list[str]:
    raw = tokens(text) + [part for token in tokens(text) if "-" in token or "_" in token for part in re.split("[-_]", token) if part]
    out = list(raw)
    for w in raw:
        s = stem(w)
        if s != w:
            out.append(s)
    return out


def bigrams(words: list[str]) -> list[str]:
    return [f"{a}_{b}" for a, b in zip(words, words[1:])]


def char_trigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[^a-z0-9]", "", text.casefold())
    if len(cleaned) < 3:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 3] for i in range(len(cleaned) - 2)}


def normalized(text: str) -> str:
    return " ".join(tokens(text.replace("-", " ")))


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    sector: str
    tasks: tuple[str, ...]
    description: str
    hub: str
    url: str
    min_vram_gb: float | None
    license: str
    formats: tuple[str, ...]
    popularity_score: float
    cpu_friendly: bool
    use_cases: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    revision: str = ""
    gated: bool = False
    hardware_note: str = ""
    download_files: tuple[str, ...] = ()
    quickstart_cmd: str = ""
    live: bool = False
    kind: str = "model"

    @property
    def title_text(self) -> str:
        return " ".join((self.name, self.id, self.hub, self.sector, *self.tasks, *self.formats))

    @property
    def search_text(self) -> str:
        return " ".join((
            self.name, self.id, self.hub, self.sector, *self.tasks, self.description,
            *self.use_cases, *self.tags, *self.formats,
        ))

    @property
    def download(self) -> str:
        if self.quickstart_cmd:
            return self.quickstart_cmd
        revision = f" --revision {self.revision}" if REVISION.fullmatch(self.revision) else ""
        files = "".join(f" {file}" for file in self.download_files)
        if self.hub != "Hugging Face":
            return ""
        option = " --repo-type dataset" if self.kind == "dataset" else ""
        return f"hf download{option} {self.id}{files}{revision}"


@dataclass(frozen=True)
class Query:
    text: str
    terms: tuple[str, ...]
    stems: tuple[str, ...]
    expanded: tuple[str, ...]
    phrases: tuple[str, ...]
    aliases: tuple[str, ...]
    tasks: tuple[str, ...]
    excluded_tasks: tuple[str, ...]
    repo_ids: tuple[str, ...]
    prefers_cpu: bool
    vram_gb: float | None
    formats: tuple[str, ...]
    hubs: tuple[str, ...]


def resource_kind(text: str) -> str:
    dataset = bool(re.search(r"\bdata\s?sets?\b", text, re.I))
    model = bool(re.search(r"\bmodels?\b", text, re.I))
    if dataset != model:
        return "dataset" if dataset else "model"
    return ""


@lru_cache(maxsize=256)
def interpret(text: str) -> Query:
    """Extract morphological stems, bigrams, synonyms, tasks, negations, and hub hints."""
    text = text.strip()
    repo_ids = tuple(dict.fromkeys(repo.casefold() for repo in REPO_ID.findall(text)))
    parts = re.split(
        r"([,;.!?](?!\d)|\bbut\b|\bwith\b|\binstead of\b|\bwithout\b|\bnot\b|"
        r"\bno\b|\bavoid\b)",
        REPO_ID.sub(" ", text).casefold(),
    )
    positive, negative = [], []
    for index, part in enumerate(parts[::2]):
        marker = parts[2 * index - 1] if index else ""
        target = negative if marker in {"instead of", "without", "not", "no", "avoid"} else positive
        target.append(normalized(part))
    included = f" {' '.join(positive)} "
    excluded = f" {' '.join(negative)} "

    # Match tasks against both raw normalized text and stemmed text.
    inc_stemmed = " ".join(stem(w) for w in included.split())
    exc_stemmed = " ".join(stem(w) for w in excluded.split())
    tasks = tuple(
        task for task, (_, _, aliases) in TASKS.items()
        if any(
            f" {normalized(phrase)} " in included
            or f" {' '.join(stem(w) for w in normalized(phrase).split())} " in f" {inc_stemmed} "
            for phrase in (task, *aliases)
        )
    )
    excluded_tasks = tuple(
        task for task, (_, _, aliases) in TASKS.items()
        if task not in tasks
        and any(
            f" {normalized(phrase)} " in excluded
            or f" {' '.join(stem(w) for w in normalized(phrase).split())} " in f" {exc_stemmed} "
            for phrase in (task, *aliases)
        )
    )
    source_aliases = {
        "Hugging Face": ("hugging face", "huggingface"), "Kaggle": ("kaggle",),
        "TensorFlow Hub": ("tensorflow hub", "tfhub"), "Ollama Library": ("ollama", "ollama library"),
        "Civitai": ("civitai",), "ModelScope": ("modelscope",), "NVIDIA NGC": ("nvidia ngc", "ngc"),
        "ONNX Model Zoo": ("onnx model zoo",), "PyTorch Hub": ("pytorch hub",),
    }
    hubs = tuple(hub for hub, names in source_aliases.items() if any(f" {n} " in included for n in names))
    for hub in hubs:
        for alias in sorted(source_aliases[hub], key=len, reverse=True):
            positive = [re.sub(rf"\b{re.escape(alias)}\b", " ", part) for part in positive]
    raw_words = [
        word for word in tokens(" ".join(positive))
        if word not in STOP_WORDS and word not in HARDWARE_TERMS and not word.isdecimal()
    ]
    terms = tuple(dict.fromkeys(raw_words))
    stems = tuple(dict.fromkeys(stem(w) for w in terms))
    expanded_list = []
    for w in (*terms, *stems):
        for syn in SYNONYMS.get(w, ()):
            if syn not in terms and syn not in expanded_list:
                expanded_list.append(syn)
    phrases = tuple(dict.fromkeys(bigrams(raw_words)))
    aliases = tuple(dict.fromkeys(
        word for task in tasks for word in tokens(task) if word not in STOP_WORDS and word not in terms
    ))
    budget = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:gb|gib)\s*(?:of\s+)?(?:vram|gpu)\b", text, re.I)
    prefers_cpu = bool(re.search(
        r"\b(?:cpu(?:[ -]only)?|laptop|without (?:a )?gpu|no gpu)\b", text, re.I
    ))
    return Query(
        text, terms, stems, tuple(expanded_list), phrases, aliases, tasks, excluded_tasks,
        repo_ids, prefers_cpu, float(budget[1]) if budget else None,
        tuple(fmt for fmt in FORMATS if f" {fmt.casefold()} " in included),
        hubs,
    )


@dataclass(frozen=True)
class Filters:
    sectors: tuple[str, ...] = ()
    max_vram_gb: float | None = None
    cpu_only: bool = False
    commercial_only: bool = False
    formats: tuple[str, ...] = ()
    hubs: tuple[str, ...] = ()
    kind: str | None = None
    dataset_formats: tuple[str, ...] = ()

    def for_query(self, query: Query) -> Filters:
        return replace(self, kind=resource_kind(query.text) if self.kind is None else self.kind,
                       hubs=self.hubs or query.hubs)

    def accepts(self, model: Model) -> bool:
        is_dataset = model.kind == "dataset"
        applicable_formats = self.dataset_formats if is_dataset else self.formats
        return (
            (not self.kind or model.kind == self.kind)
            and (not self.sectors or model.sector in self.sectors)
            and (not self.hubs or model.hub in self.hubs or (model.hub == "TensorFlow Hub" and "Kaggle" in self.hubs))
            and (is_dataset or not self.cpu_only or model.cpu_friendly)
            and (is_dataset or self.max_vram_gb is None or (
                model.min_vram_gb is not None and model.min_vram_gb <= self.max_vram_gb
            ))
            and (not self.commercial_only or model.license.casefold().replace(" ", "-") in COMMERCIAL_LICENSES)
            and (not applicable_formats or bool(set(applicable_formats).intersection(model.formats)))
        )


def load_catalog(path: Path = CATALOG_PATH) -> tuple[Model, ...]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    models = tuple(Model(**{
        **row,
        "hub": "Kaggle" if row["hub"] == "Kaggle Models" else row["hub"],
        **{key: tuple(row.get(key, ())) for key in (
            "tasks", "formats", "use_cases", "tags", "download_files",
        )},
    }) for row in rows if row["hub"] != "Hugging Face Papers")
    if (
        not models or len({(model.kind, model.hub.casefold(), model.id.casefold()) for model in models}) != len(models)
        or any(
            not model.id
            or not model.url.startswith("https://")
            or model.sector not in SECTORS
            or not model.tasks
            or not 0 <= model.popularity_score <= 1
            or (model.min_vram_gb is not None and (not math.isfinite(model.min_vram_gb) or model.min_vram_gb < 0))
            for model in models
        )
    ):
        raise ValueError("Invalid or duplicate model metadata in models_catalog.json")
    return models


@dataclass(frozen=True)
class Match:
    model: Model
    score: int
    reason: str


def _doc_tokens(model: Model) -> list[str]:
    base = stemmed_tokens(model.search_text)
    title = stemmed_tokens(model.title_text)
    return [*base, *title, *title, *bigrams(tokens(model.search_text))]


class SearchIndex:
    """Immutable multi-field BM25 + MiniLM + fuzzy n-gram hybrid index."""

    def __init__(self, models: tuple[Model, ...], *, semantic: bool = True) -> None:
        self.models = models
        documents = [_doc_tokens(model) for model in models]
        self.bm25 = BM25Okapi(documents)
        self.documents = tuple(frozenset(document) for document in documents)
        self.title_trigrams = tuple(char_trigrams(f"{model.id} {model.name}") for model in models)
        self.name_vocabulary = sorted({w for m in models for w in tokens(normalized(m.name)) if len(w) >= 4})
        self.encoder = None
        self.embeddings = None
        self.encoder_lock = Lock()
        if semantic:
            self._load_encoder()

    def _load_encoder(self) -> None:
        cache_folder = None
        if not isinstance(try_to_load_from_cache(ENCODER, "model.safetensors"), str):
            local_cache = Path(sys.prefix) / "hf-cache" / "hub"
            if os.getenv("HF_HOME") or not isinstance(
                try_to_load_from_cache(ENCODER, "model.safetensors", cache_dir=local_cache), str
            ):
                return
            cache_folder = str(local_cache)
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(min(2, torch.get_num_threads()))
            encoder = SentenceTransformer(ENCODER, device="cpu", local_files_only=True, cache_folder=cache_folder)
            self.embeddings = encoder.encode(
                [model.search_text for model in self.models],
                normalize_embeddings=True, show_progress_bar=False,
            )
            self.encoder = encoder
        except (ImportError, OSError, RuntimeError, ValueError):
            LOGGER.warning("Sentence encoder unavailable. Using BM25.", exc_info=True)

    def search(
        self, query: Query, filters: Filters = Filters(), live: Iterable[Model] = (),
    ) -> list[Match]:
        filters = filters.for_query(query)
        if not (query.terms or query.tasks or query.repo_ids):
            if re.search(r"\b(?:datasets?|models?)\b", query.text, re.I):
                return [Match(m, 0, "Catalog entry") for m in sorted(self.models, key=lambda m: m.name.casefold()) if filters.accepts(m)]
            return []
        extras = tuple(live)
        known = {(model.kind, model.hub.casefold(), model.id.casefold()) for model in self.models}
        unique = {
            (model.kind, model.hub.casefold(), model.id.casefold()): model
            for model in extras
            if (model.kind, model.hub.casefold(), model.id.casefold()) not in known
        }
        models = (*self.models, *unique.values())
        if unique:
            extra_docs = [_doc_tokens(m) for m in unique.values()]
            documents = (*self.documents, *(frozenset(d) for d in extra_docs))
            trigrams = (*self.title_trigrams, *(char_trigrams(f"{m.id} {m.name}") for m in unique.values()))
            bm25 = BM25Okapi([_doc_tokens(m) for m in models])
        else:
            documents, trigrams, bm25 = self.documents, self.title_trigrams, self.bm25

        bm25_query = [
            *query.terms, *query.terms, *query.stems,
            *query.phrases, *query.phrases,
            *query.aliases, *query.expanded,
        ]
        corrections = {}
        for term in query.terms:
            if len(term) >= 5 and term not in bm25.idf:
                closest = get_close_matches(term, self.name_vocabulary, n=1, cutoff=0.83)
                if closest:
                    corrections[term] = closest[0]
        lexical = bm25.get_scores(bm25_query + list(corrections.values()))
        similarities = self._similarities(query.text, tuple(unique.values()))
        q_trigrams = [char_trigrams(t) for t in query.terms if len(t) >= 4]

        evidence: dict[int, tuple[float, float, float, int, tuple[str, ...], tuple[str, ...], bool]] = {}
        for index, (model, document, m_trigrams) in enumerate(zip(models, documents, trigrams)):
            if not filters.accepts(model):
                continue
            model_tasks = {task.casefold() for task in model.tasks}
            task_hits = tuple(task for task in query.tasks if task.casefold() in model_tasks)
            if not task_hits and model_tasks.intersection(task.casefold() for task in query.excluded_tasks):
                continue
            exact_id = model.id.casefold() in query.repo_ids
            # Match both exact terms and stemmed terms against document.
            hits = tuple(
                term for term in query.terms
                if (term in document or stem(term) in document) and term not in GENERIC_TERMS
            )
            syn_hits = tuple(s for s in query.expanded if s in document)
            fuzzy_sim = 0.0
            if q_trigrams and m_trigrams:
                fuzzy_sim = max(
                    len(qt & m_trigrams) / len(qt | m_trigrams) for qt in q_trigrams
                )
            if set(corrections.values()).intersection(tokens(normalized(model.name))):
                fuzzy_sim = max(fuzzy_sim, 0.85)
            semantic = float(similarities[index])
            lexical_match = bool(hits) or bool(syn_hits)
            # Qualify if: exact repo ID, task match, meaningful lexical/fuzzy match, or semantic match.
            if not (exact_id or task_hits or hits or fuzzy_sim >= 0.45 or semantic >= 0.43):
                continue
            # If user asked for a specific task and this model didn't match that task, require >=2 hits or strong semantic.
            if query.tasks and not task_hits and not exact_id and len(hits) < 2 and semantic < 0.50 and fuzzy_sim < 0.8:
                continue
            lexical_score = float(lexical[index]) if (lexical_match or task_hits or exact_id) else 0.0
            evidence[index] = (
                lexical_score, semantic, fuzzy_sim, int(exact_id), task_hits, hits or syn_hits, lexical_match
            )

        if not evidence:
            return []
        lexical_rank = _ranks({i: v[0] for i, v in evidence.items() if v[0] > 0})
        semantic_rank = _ranks({i: v[1] for i, v in evidence.items() if v[1] >= 0.22})
        results = []
        for index, (_, semantic, fuzzy_sim, exact, task_hits, hits, lexical_match) in evidence.items():
            model = models[index]
            fused = 0.0
            if index in lexical_rank:
                fused += 0.55 * 11 / (10 + lexical_rank[index])
            if index in semantic_rank:
                fused += 0.45 * 11 / (10 + semantic_rank[index])
            fit = (query.prefers_cpu and model.cpu_friendly) or (
                query.vram_gb is not None and model.min_vram_gb is not None
                and model.min_vram_gb <= query.vram_gb
            )
            format_fit = bool(set(query.formats).intersection(model.formats))
            hub_fit = model.hub in query.hubs
            strength = (
                fused + 0.18 * len(set(query.terms).intersection(tokens(normalized(model.name))))
                + 0.7 * (" ".join(query.terms) == normalized(model.name))
                + 1.0 * exact + 0.45 * bool(task_hits) + 0.15 * hub_fit
                + 0.08 * (fuzzy_sim >= 0.45) + 0.06 * fit + 0.05 * format_fit
                + 0.022 * len(hits) * lexical_match + 0.014 * model.popularity_score
            )
            reason = []
            if exact:
                reason.append("Exact repository match")
            if task_hits:
                reason.append("Task match · " + ", ".join(task_hits))
            if hits and lexical_match:
                reason.append("Matched terms · " + ", ".join(hits[:4]))
            if fuzzy_sim >= 0.45 and not exact:
                reason.append("Name similarity")
            if not reason and semantic >= 0.28:
                reason.append("Semantic match to tasks and use cases")
            if hub_fit:
                reason.append(f"From {model.hub}")
            if fit:
                reason.append(
                    "Supports CPU inference" if query.prefers_cpu and model.cpu_friendly
                    else "Fits requested VRAM estimate"
                )
            if format_fit:
                reason.append("Available in requested format")
            results.append((strength, model, " • ".join(reason)))

        results.sort(key=lambda match: (-match[0], match[1].id.casefold()))
        best = results[0][0]
        return [Match(model, max(1, round(100 * strength / best)), reason) for strength, model, reason in results]

    def rank_keywords(self, query: Query, limit: int = 6) -> tuple[str, ...]:
        """Rank extracted query terms by catalog IDF so high-signal technical keywords lead."""
        idf = self.bm25.idf
        scored = []
        for pos, term in enumerate(query.terms):
            score = max(idf.get(term, 0.0), idf.get(stem(term), 0.0))
            if term in GENERIC_TERMS:
                score *= 0.25
            if any(term in phrase for phrase in query.phrases):
                score += 0.3
            scored.append((score, -pos, term))
        scored.sort(reverse=True)
        return tuple(term for _, _, term in scored[:limit])
    def _similarities(self, text: str, extras: tuple[Model, ...]) -> np.ndarray:
        if self.encoder is None:
            return np.zeros(len(self.models) + len(extras))
        inputs = [text, *(model.search_text for model in extras)]
        try:
            with self.encoder_lock:
                vectors = self.encoder.encode(inputs, normalize_embeddings=True, show_progress_bar=False)
            base = np.dot(self.embeddings, vectors[0])
            return np.concatenate((base, np.dot(vectors[1:], vectors[0]))) if extras else base
        except (OSError, RuntimeError, ValueError):
            LOGGER.warning("Query embedding failed. Using BM25.", exc_info=True)
            return np.zeros(len(self.models) + len(extras))


def _ranks(scores: dict[int, float]) -> dict[int, int]:
    """Give equally scored candidates the same rank."""
    ranks, previous, rank = {}, None, 0
    for position, (index, score) in enumerate(sorted(scores.items(), key=lambda item: -item[1]), 1):
        if score != previous:
            rank = position
        ranks[index], previous = rank, score
    return ranks


def hub_lookup(query: Query, index: SearchIndex | None = None) -> tuple[str, str, str]:
    """Repository search is a substring lookup. Send a short name and independently query task metadata."""
    generic = GENERIC_TERMS | {"turn", "read", "predict", "predicting", "detect", "identify", "classify",
                               "predicting", "train", "scanned", "extract", "recognize", "convert", "recognise"}
    task_words = {w for task in query.tasks for w in tokens(task)}
    terms = [t for t in query.terms if t not in generic and t not in task_words]
    if index and terms:
        # A novel proper name or domain term is often more informative than a common verb.
        idf = index.bm25.idf
        terms.sort(key=lambda t: idf.get(t, max(idf.values(), default=1.0)), reverse=True)
    name = query.repo_ids[0] if query.repo_ids else next(iter(terms), "")
    for task in query.tasks:
        sector, pipeline, _ = TASKS[task]
        if pipeline and not query.repo_ids:
            # A canonical task is more useful than a verb such as "turn" for provider text search.
            fallback = {"speech recognition": "speech", "text embeddings": "embeddings", "OCR": "ocr"}
            return pipeline, name or fallback.get(task, task), SECTORS[sector]
    return "", name or next(iter(query.terms), ""), ""


SECTOR_WORDS = {
    SECTORS[0]: ("llama", "gemma", "chatbot", "instruction tuning", "language modeling", "question answering", "sentiment", "text classification"),
    SECTORS[1]: ("code", "coder", "programming", "code generation"),
    SECTORS[2]: ("computer vision", "image classification", "object detection", "ocr", "mnist", "image", "imagenet", "segmentation"),
    SECTORS[3]: ("audio", "speech", "sound", "whisper", "music"),
    SECTORS[4]: ("diffusion", "image generation", "text to image", "mesh", "3d"),
    SECTORS[5]: ("robotics", "robot", "robot manipulation"),
    SECTORS[6]: ("biology", "protein", "biomedical", "scientific", "astronomy"),
    SECTORS[7]: ("forecasting", "tabular", "time series", "spreadsheet", "regression"),
    SECTORS[8]: ("embedding", "embeddings", "retrieval", "reranker", "sentence similarity"),
}


def classify(title: str, tags: tuple[str, ...], pipeline: str) -> tuple[str, tuple[str, ...]]:
    """Classify from the record itself. Unknown metadata stays unclassified."""
    labels = [normalized(tag.removeprefix("task_categories:").replace("_", " ")) for tag in tags]
    text = " " + normalized(" ".join((title.replace("_", " "), *labels, pipeline))) + " "
    tasks = [task for task, (_, _, aliases) in TASKS.items() if any(
        f" {normalized(phrase)} " in text for phrase in (task, *aliases)
    )]
    for tag in (pipeline, *(t.split(":", 1)[1] for t in tags if t.startswith("task_categories:"))):
        if not tag:
            continue
        mapped = [task for task, (_, hf, _) in TASKS.items() if hf == tag]
        label = mapped[0] if len(mapped) == 1 and tag != "image-to-text" else normalized(tag)
        tasks.append(label)
    scores = {sector: sum(len(word.split()) for word in words if f" {word} " in text)
              for sector, words in SECTOR_WORDS.items()}
    for task in set(tasks):
        if task in TASKS:
            scores[SECTORS[TASKS[task][0]]] += 3
    sector = max(scores, key=scores.get)
    if not scores[sector]:
        sector = PIPELINE_SECTORS.get(pipeline, "Unclassified")
    return sector, tuple(dict.fromkeys(tasks))


def hf_resources(kind: str, pipeline: str, term: str) -> tuple[Model, ...]:
    api = HfApi(token=False)
    args = dict(sort="downloads", limit=24, token=False, expand=["tags", "downloads", "gated", "sha", "cardData"])
    if kind == "model":
        args["expand"].append("pipeline_tag")
        infos = api.list_models(search=term or None, pipeline_tag=pipeline or None, **args)
    else:
        infos = api.list_datasets(search=term or None, task_categories=pipeline or None, **args)
    out = []
    for info in infos:
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", info.id, re.ASCII):
            continue
        tags = tuple(info.tags or ())
        card = getattr(info, "card_data", None)
        license_name = next((t[8:] for t in tags if t.startswith("license:")), "Unknown")
        if license_name == "other":
            license_name = getattr(card, "license_name", None) or "Custom license"
        pipeline_tag = getattr(info, "pipeline_tag", None) or ""
        sector, tasks = classify(info.id, tags, pipeline_tag)
        formats = tuple(fmt for fmt in (*FORMATS, *DATA_FORMATS) if
                        {fmt.lower(), "format:" + fmt.lower(), "modality:" + fmt.lower()}.intersection(tags))
        prefix = "datasets/" if kind == "dataset" else ""
        description = getattr(info, "description", None) or (
            "Hub tasks: " + ", ".join(tasks) if tasks else "See the repository card for details."
        )
        out.append(Model(info.id, info.id.split("/")[-1], sector, tasks, description[:320],
                         "Hugging Face", f"https://huggingface.co/{prefix}{info.id}", None,
                         license_name, formats, min(1, math.log10(1 + (info.downloads or 0)) / 7),
                         False, tags=tags[:60], revision=info.sha or "", gated=bool(info.gated),
                         kind=kind, live=True))
    return tuple(out)


def kaggle_resources(kind: str, term: str, tensorflow_only: bool = False) -> tuple[Model, ...]:
    params = {"search": term, "pageSize": 10}
    response = httpx.get(f"https://api.kaggle.com/v1/{kind}s/list", params=params,
                         timeout=2.5, follow_redirects=True)
    response.raise_for_status()
    data = response.json()
    rows = data["models"] if kind == "model" else data
    out = []
    for row in rows[:16]:
        ref = row.get("ref", "")
        if not REPO_ID.fullmatch(ref):
            continue
        tags = tuple(t["name"] for t in row.get("tags", []) if isinstance(t, dict) and t.get("name"))
        title = row.get("title") or ref
        summary = row.get("subtitle") or ""
        variants = row.get("instances") or [{}] if kind == "model" else [{}]
        seen_frameworks = set()
        for variant in variants:
            framework = str(variant.get("framework", ""))
            slug = variant.get("slug", "")
            if slug and not re.fullmatch(r"[\w.-]+", slug, re.ASCII):
                continue
            tf = framework.lower().startswith("tensorflow") and (
                "tfhub" in str(variant.get("usage", "")).lower()
                or "tensorflow hub" in str(variant.get("usage", "")).lower()
                or "tensorflow_hub" in str(variant.get("usage", "")).lower())
            if tensorflow_only and not tf:
                continue
            family = (framework.casefold(), tf)
            if family in seen_frameworks:
                continue
            seen_frameworks.add(family)
            handle = f"{ref}/{framework.lower()}/{slug}" if framework and slug else ref
            hub = "TensorFlow Hub" if tf else "Kaggle"
            url = f"https://www.kaggle.com/{kind}s/{handle}"
            overview = (variant.get("overview") or summary)[:320]
            sector, tasks = classify(" ".join((title, slug, overview)), tags, "")
            license_name = variant.get("licenseName") or row.get("licenseName") or "Unknown"
            formats = tuple(fmt for fmt in FORMATS if framework.lower().startswith(fmt.lower()))
            cmd = f"kaggle datasets download -d {ref}" if kind == "dataset" else (
                f'python -c "import kagglehub; kagglehub.model_download(\'{handle}\')"' if handle != ref else ""
            )
            out.append(Model(handle, title + (f" · {slug}" if slug else ""), sector, tasks, overview,
                             hub, url, None, license_name, formats, min(1, math.log10(1 + (row.get("downloadCount") or 0))/7),
                             False, tags=tags, quickstart_cmd=cmd, kind=kind, live=True))
            if len(out) >= 32:
                return tuple(out)
    return tuple(out)


def _ollama(name: str) -> list[Model]:
    if not name:
        return []
    r = httpx.get(
        "https://ollama.com/library", params={"q": name},
        timeout=2.0, follow_redirects=True,
    )
    r.raise_for_status()
    slugs = list(dict.fromkeys(re.findall(r'href="/library/([a-z0-9._-]+)"', r.text)))[:5]
    return [
        Model(
            id=f"ollama/{slug}", name=slug,
            sector=classify(slug, (), "")[0],
            tasks=classify(slug, (), "")[1],
            description=f"Quantized model in the Ollama Library for one-command local CPU/GPU execution.",
            hub="Ollama Library", url=f"https://ollama.com/library/{slug}",
            min_vram_gb=None, license="See Ollama model page",
            formats=(), popularity_score=0.0, cpu_friendly=False,
            tags=("ollama", "gguf", "quantized", "local"),
            quickstart_cmd=f"ollama run {slug}", live=True,
        )
        for slug in slugs
    ]

def _civitai(name: str) -> list[Model]:
    if not name:
        return []
    r = httpx.get(
        "https://civitai.com/api/v1/models",
        params={"query": name, "limit": 8, "nsfw": "false"},
        timeout=2.0, follow_redirects=True,
    )
    r.raise_for_status()
    out = []
    for item in r.json().get("items", []):
        mid = item.get("id")
        mname = item.get("name")
        if not (mid and mname):
            continue
        mtype = (item.get("type") or "Checkpoint").lower()
        tags = tuple((item.get("tags") or [])[:10])
        out.append(Model(
            id=f"civitai/{mid}", name=mname,
            sector="Image, Video & 3D",
            tasks=("text to image", mtype),
            description=f"Civitai {mtype} release. Check base model compatibility and license on the model page.",
            hub="Civitai", url=f"https://civitai.com/models/{mid}",
            min_vram_gb=None, license="See Civitai model page",
            formats=(), popularity_score=0.0, cpu_friendly=False,
            tags=tags, quickstart_cmd=f"# Download from https://civitai.com/models/{mid}", live=True,
        ))
    return out


# Keep outstanding network work bounded even when a provider takes longer than its deadline.
_PROVIDER_POOL = ThreadPoolExecutor(max_workers=12, thread_name_prefix="model-finder-provider")
_PROVIDER_SLOTS = BoundedSemaphore(12)


def lookup_sources(pipeline: str, name: str, hubs: tuple[str, ...] = (), kind: str = "") -> tuple[tuple[Model, ...], tuple[str, ...]]:
    jobs = []
    def add(source, fn, *args):
        jobs.append((source, fn, args))

    for resource_kind in ("model", "dataset"):
        if kind and kind != resource_kind:
            continue
        if not hubs or "Hugging Face" in hubs:
            if name:
                add("Hugging Face", hf_resources, resource_kind, "", name)
            if pipeline:
                add("Hugging Face", hf_resources, resource_kind, pipeline, "")
        if name and (not hubs or "Kaggle" in hubs or (resource_kind == "model" and "TensorFlow Hub" in hubs)):
            tf_only = bool(hubs and "TensorFlow Hub" in hubs and "Kaggle" not in hubs)
            add("Kaggle", kaggle_resources, resource_kind, name, tf_only)
    if name and kind != "dataset":
        for source, fn in (("Ollama Library", _ollama), ("Civitai", _civitai)):
            if not hubs or source in hubs:
                add(source, fn, name)
    futures, unavailable = {}, set()
    for source, fn, args in jobs:
        if not _PROVIDER_SLOTS.acquire(blocking=False):
            unavailable.add(source)
            continue
        try:
            future = _PROVIDER_POOL.submit(fn, *args)
        except RuntimeError:
            _PROVIDER_SLOTS.release()
            raise
        future.add_done_callback(lambda _: _PROVIDER_SLOTS.release())
        futures[future] = source
    done, pending = wait(futures, timeout=2.65)
    found = {}
    for future in done:
        try:
            for model in future.result():
                found[(model.kind, model.hub, model.id.casefold())] = model
        except (httpx.HTTPError, OSError, ValueError, KeyError, RuntimeError) as error:
            unavailable.add(futures[future])
            LOGGER.info("Unavailable source %s: %s", futures[future], type(error).__name__)
    for future in pending:
        unavailable.add(futures[future])
        future.cancel()
    return tuple(found[k] for k in sorted(found)), tuple(sorted(unavailable))


def fetch_hub(pipeline: str, name: str, sector_hint: str = "") -> tuple[Model, ...]:
    return lookup_sources(pipeline, name, kind="model")[0]


def fetch_datasets(name: str, sector_hint: str = "") -> tuple[Model, ...]:
    return lookup_sources("", name, kind="dataset")[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the optional local search encoder.")
    parser.add_argument("--prefetch-encoder", action="store_true")
    arguments = parser.parse_args()
    if arguments.prefetch_encoder:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(ENCODER, device="cpu")
        print(f"Cached {ENCODER}")
    else:
        parser.print_help()
