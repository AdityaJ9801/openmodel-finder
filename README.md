# OpenModel Finder

Describe an AI project in plain language and browse matching open-weight models. OpenModel Finder is a standalone Streamlit app with a retro-editorial Neubrutalist search screen and a catalog of 68 releases across nine AI sectors.

## Run locally

Use Python 3.11 or 3.12. Run these commands from the `openmodel-finder` directory so Streamlit reads the project's theme.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` for each command. On macOS, install the platform's `torch` wheel from PyPI without the PyTorch index argument.

To enable hybrid search, download the MiniLM encoder once while online.

```powershell
.venv\Scripts\python.exe search_engine.py --prefetch-encoder
```

Start or restart Streamlit after the download. During normal operation the app loads MiniLM from the local Hugging Face cache and can run offline. If the encoder or its dependencies are unavailable, BM25 search starts using the bundled catalog. The app never loads the recommended models. Each result offers a download command and a link to its model card.

## How search works

1. The query parser extracts technical terms, model IDs, formats, tasks, and hardware preferences. For example, “turn meeting recordings into text on my laptop” gives the keyword search a speech recognition signal and favors verified CPU options.
2. BM25 scores exact terms and inferred task aliases. MiniLM embeds the full query for cosine matching against cached model embeddings. Exact IDs, relevant lexical matches, and candidates above the semantic cutoff qualify for the list.
3. Reciprocal rank fusion combines the signals. A reranker adjusts for task match, hardware or format fit, and popularity. Scores express relevance relative to the top match in the current result set. All qualifying results pass through the selected filters and appear in rank order.
4. Optional live search sends a task tag or model search term to Hugging Face. Local results appear immediately. A bounded worker fetches up to 16 public candidates. The app stops waiting after three seconds, deduplicates by repository ID, and retains verified catalog data for entries it already knows.

Catalog links and licenses come from the referenced releases, which are pinned in the download snippets. The commercial-friendly filter uses the Apache-2.0, MIT, BSD-2-Clause, and BSD-3-Clause allowlist. VRAM figures are estimates for inference and depend on precision, input size, and runtime. The CPU filter uses separately curated CPU candidates intended for constrained setups with small inputs. Live results with unknown hardware, license, or format are excluded when an active filter requires that information.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Search screen, filters, result cards, caching, and live lookup coordination |
| `search_engine.py` | NLP query parsing, retrieval, scoring, and Hub metadata conversion |
| `models_catalog.json` | Local model metadata and verified repository revisions |
| `requirements.txt` | Python runtime dependencies |
| `tests/test_search.py` | Catalog, ranking, filtering, and Streamlit regression checks |

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
