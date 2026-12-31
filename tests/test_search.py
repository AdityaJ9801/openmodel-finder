import unittest
from dataclasses import replace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from search_engine import (
    CATALOG_PATH, COMMERCIAL_LICENSES, SECTORS, Filters, SearchIndex,
    fetch_hub, interpret, load_catalog,
)


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.index = SearchIndex(cls.catalog, semantic=False)

    def search(self, text, filters=Filters(), live=()):
        return self.index.search(interpret(text), filters, live)

    def test_catalog_has_all_sectors_and_pinned_releases(self):
        self.assertGreaterEqual(len(self.catalog), 80)
        self.assertEqual(set(SECTORS), {model.sector for model in self.catalog})
        self.assertGreaterEqual(len({model.hub for model in self.catalog}), 8)
        for model in self.catalog:
            self.assertTrue(model.url.startswith("https://"))
            self.assertTrue(model.download)
            self.assertNotIn(model.license.casefold(), {"unknown", "other", ""})
            if model.hub == "Hugging Face":
                self.assertEqual(model.url, f"https://huggingface.co/{model.id}")
                self.assertRegex(model.revision, r"^[0-9a-f]{40}$")
                self.assertIn(f"--revision {model.revision}", model.download)

    def test_aliases_find_candidates_across_all_sectors(self):
        cases = {
            "An offline chatbot": "LLMs & Reasoning",
            "Autocomplete code inside my editor": "Code",
            "Read part numbers off boxes": "Computer Vision",
            "Turn meeting recordings into text on my laptop": "Audio & Speech",
            "Create a 3D mesh from a photo": "Image, Video & 3D",
            "Control a robot arm for pick and place": "Robotics & Embodied AI",
            "Compare protein embeddings from existing records": "Science & Bio",
            "Forecast weekly sales": "Time-Series & Tabular",
            "Semantic search of documents": "Embeddings & RAG",
        }
        for text, sector in cases.items():
            with self.subTest(query=text):
                self.assertEqual(self.search(text)[0].model.sector, sector)

    def test_model_id_outranks_other_candidates(self):
        repo = "bartowski/Qwen2.5-1.5B-Instruct-GGUF"
        matches = self.search(f"Do you have {repo} for local inference?")
        self.assertEqual(matches[0].model.id, repo)
        self.assertIn("Exact repository match", matches[0].reason)

    def test_all_relevant_matches_and_no_match_behavior(self):
        matches = self.search("Read part numbers off boxes")
        self.assertGreater(len(matches), 3)
        self.assertTrue(all(match.model.sector == "Computer Vision" for match in matches))
        self.assertTrue(all("OCR" in match.model.tasks for match in matches[:5]))
        self.assertNotIn("meta-llama/Llama-3.1-8B-Instruct", [m.model.id for m in matches])
        self.assertNotIn("openai/whisper-large-v3", [m.model.id for m in matches])
        self.assertEqual([m.score for m in matches], sorted((m.score for m in matches), reverse=True))
        self.assertEqual(self.search("qzxwvy xyzwqj"), [])

    def test_nlp_stemming_synonyms_and_multi_hub_filters(self):
        # Inflected + synonym queries that previously failed exact substring matching
        cracks = self.search("detecting cracks on metal parts")
        self.assertTrue(cracks)
        self.assertIn("object detection", cracks[0].model.tasks)

        medical = self.search("medical mri segmentation")
        self.assertTrue(medical)
        self.assertEqual(medical[0].model.hub, "NVIDIA NGC")

        ollama = self.search("offline quantized coding assistant", Filters(hubs=("Ollama Library",)))
        self.assertTrue(ollama)
        self.assertTrue(all(m.model.hub == "Ollama Library" for m in ollama))

        civitai = self.search("civitai flux checkpoint")
        self.assertTrue(civitai)
        self.assertEqual(civitai[0].model.hub, "Civitai")

    def test_negation_and_combined_filters(self):
        query = interpret("Speech recognition, not text to speech. Runs on 8 GB VRAM.")
        self.assertIn("speech recognition", query.tasks)
        self.assertIn("text to speech", query.excluded_tasks)
        self.assertEqual(query.vram_gb, 8)
        filters = Filters(("Audio & Speech",), 2, True, True, ("SafeTensors",))
        matches = self.search(query.text, filters)
        self.assertTrue(matches)
        for match in matches:
            self.assertTrue(match.model.cpu_friendly)
            self.assertLessEqual(match.model.min_vram_gb, 2)
            self.assertIn(match.model.license.casefold(), COMMERCIAL_LICENSES)
            self.assertIn("SafeTensors", match.model.formats)
            self.assertNotIn("text to speech", match.model.tasks)

    def test_live_metadata_cannot_replace_curated_release(self):
        model = next(model for model in self.catalog if model.id == "openai/whisper-base")
        duplicate = replace(model, name="Duplicate", live=True)
        remote = replace(
            model, id="sample/whisper-new", name="Whisper New", live=True,
            min_vram_gb=None, cpu_friendly=False,
        )
        combined = self.search("speech recognition", live=(duplicate, remote))
        ids = [match.model.id for match in combined]
        self.assertEqual(ids.count(model.id), 1)
        self.assertIn(remote.id, ids)
        self.assertNotIn("Duplicate", [match.model.name for match in combined])
        filtered = self.search("speech recognition", Filters(max_vram_gb=8), (remote,))
        self.assertNotIn(remote.id, [match.model.id for match in filtered])

    def test_hub_metadata_mapping(self):
        with patch("search_engine.HfApi") as api:
            info = api.return_value.list_models.return_value = [type("Info", (), {
                "id": "example/voice-model",
                "tags": ["safetensors", "license:mit"],
                "pipeline_tag": "automatic-speech-recognition",
                "downloads": 2000,
                "sha": "",
                "gated": False,
            })()]
            matches = fetch_hub("automatic-speech-recognition", "", "Audio & Speech")
        self.assertEqual(matches[0].id, info[0].id)
        self.assertIn("speech recognition", matches[0].tasks)
        self.assertIsNone(matches[0].min_vram_gb)
        self.assertTrue(matches[0].live)


class AppTests(unittest.TestCase):
    def test_landing_example_opens_full_results_and_keeps_query(self):
        with (
            patch("search_engine.try_to_load_from_cache", return_value=None),
            patch("search_engine.fetch_hub", return_value=()),
            patch("search_engine.fetch_datasets", return_value=()),
        ):
            app = AppTest.from_file(str(CATALOG_PATH.with_name("app.py"))).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.subheader)
            next(button for button in app.button if button.label == "Read scanned labels").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Read part numbers", app.text_input(key="finder_input").value)
            self.assertGreater(len(app.expander), 3)
            app.toggle[0].set_value(True).run()
            self.assertFalse(app.exception)
            self.assertNotIn("AGPL-3.0", " ".join(c.value for c in app.caption))
            app.toggle[1].set_value(False).run()
            app.text_input(key="finder_input").set_value("qzxwvy xyzwqj")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("No models matched" in info.value for info in app.info))

    def test_live_outage_and_expired_query_keep_local_results(self):
        from concurrent.futures import Future
        import httpx

        expired = Future()
        expired.set_result((1e18, (), ()))

        with (
            patch("search_engine.try_to_load_from_cache", return_value=None),
            patch("search_engine.fetch_hub", side_effect=httpx.ConnectError("offline")),
            patch("search_engine.fetch_datasets", return_value=()),
        ):
            app = AppTest.from_file(str(CATALOG_PATH.with_name("app.py"))).run()
            next(b for b in app.button if b.label == "Read scanned labels").click().run()
            self.assertFalse(app.exception)
            self.assertGreater(len(app.expander), 3)
            self.assertTrue(any("unavailable" in c.value for c in app.caption))

        with (
            patch("search_engine.try_to_load_from_cache", return_value=None),
            patch("search_engine.fetch_hub", return_value=()),
            patch("search_engine.fetch_datasets", return_value=()),
        ):
            app = AppTest.from_file(str(CATALOG_PATH.with_name("app.py"))).run()
            next(b for b in app.button if b.label == "Read scanned labels").click().run()
            app.session_state["finder_live"] = {"future": expired, "deadline": 0.0}
            app.run()
            self.assertFalse(app.exception)
            self.assertGreater(len(app.expander), 3)
            self.assertTrue(any("three seconds" in c.value for c in app.caption))


if __name__ == "__main__":
    unittest.main()
