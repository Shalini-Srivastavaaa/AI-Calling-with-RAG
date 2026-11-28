import os
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from rag import knowledge_base as kbmod  # noqa: E402
from rag.knowledge_base import KnowledgeBase, chunk_text  # noqa: E402

DIM = 256


def fake_embed(texts, task_type):
    """Deterministic bag-of-words embedding so tests need no API key."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.lower().replace(".", " ").replace(",", " ").split():
            out[row, zlib.crc32(word.encode()) % DIM] += 1
    return out


class ChunkingTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(chunk_text("  \n "), [])

    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk_text("hello world"), ["hello world"])

    def test_long_text_is_split_within_size(self):
        text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
        chunks = chunk_text(text, size=500, overlap=50)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c) <= 600 for c in chunks))

    def test_single_giant_paragraph_is_split(self):
        chunks = chunk_text("This is a sentence. " * 200, size=300)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c) <= 300 + 150 for c in chunks))  # size + overlap tail


class KnowledgeBaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.kb = KnowledgeBase(self.tmp.name, embed_fn=fake_embed)

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_finds_relevant_chunk(self):
        self.kb.add_document("faq.md", "Clinic opening hours are nine to seven.\n\nParking is free in the basement.")
        self.kb.add_document("fees.md", "Consultation fee is five hundred rupees for a physician.")
        top = self.kb.search("what are the opening hours", k=1)[0]
        self.assertIn("opening hours", top["text"])

    def test_assistant_scoping(self):
        self.kb.add_document("a.md", "Secret alpha policy.", assistant_id=1)
        self.kb.add_document("shared.md", "Shared general policy.", assistant_id=None)
        texts = [r["text"] for r in self.kb.search("policy", assistant_id=2, k=5)]
        self.assertEqual(texts, ["Shared general policy."])
        self.assertTrue(self.kb.has_documents(1))
        self.assertTrue(self.kb.has_documents(2))  # shared doc is visible

    def test_delete_and_list(self):
        doc_id, n = self.kb.add_document("x.md", "Some text here.")
        self.assertEqual(self.kb.list_documents()[0]["chunks"], n)
        self.assertTrue(self.kb.delete_document(doc_id))
        self.assertFalse(self.kb.delete_document(doc_id))
        self.assertEqual(self.kb.search("text"), [])
        self.assertFalse(self.kb.has_documents())

    def test_second_instance_sees_writes(self):
        reader = KnowledgeBase(self.tmp.name, embed_fn=fake_embed)  # like the agent process
        self.assertEqual(reader.search("fees"), [])
        self.kb.add_document("fees.md", "Fees are five hundred rupees.")
        self.assertEqual(len(reader.search("fees")), 1)

    def test_progress_is_reported_per_batch(self):
        seen = []
        text = "\n\n".join(f"Paragraph number {i} " * 30 for i in range(200))
        _, n = self.kb.add_document("big.md", text, progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(seen[0], (0, n))
        self.assertEqual(seen[-1], (n, n))
        self.assertEqual([d for d, _ in seen], sorted(d for d, _ in seen))
        self.assertGreater(len(seen), 3)

    def test_chunk_limit_and_failure_leave_nothing_behind(self):
        with self.assertRaises(ValueError) as ctx:
            self.kb.add_document("long.md", "word " * 5000, max_chunks=2)
        self.assertIn("too large", str(ctx.exception))
        self.assertEqual(self.kb.list_documents(), [])

    def test_embedding_size_change_is_rejected(self):
        self.kb.add_document("a.md", "First document text.")
        other = KnowledgeBase(self.tmp.name, embed_fn=lambda texts, t: np.ones((len(texts), 8), dtype=np.float32))
        with self.assertRaises(ValueError):
            other.add_document("b.md", "Second document text.")

    def test_empty_document_rejected(self):
        with self.assertRaises(ValueError):
            self.kb.add_document("empty.md", "   ")


def blind_embed(texts, task_type):
    """Every text gets the same vector, so vector search carries no information at all."""
    return np.ones((len(texts), 8), dtype=np.float32)


class HybridSearchTests(unittest.TestCase):
    DOC = ("Opening hours are nine to seven.\n\nParking is free in the basement.\n\n"
           "Refund code ZX-9041 applies to pharmacy returns.\n\nThe canteen serves tea.\n\nLifts are on the left.")

    def make(self, embed_fn=fake_embed):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        kb = KnowledgeBase(tmp.name, embed_fn=embed_fn)
        kb.add_document("faq.md", self.DOC, chunk_size=60, overlap=0)  # about one paragraph per chunk
        return kb

    def test_keyword_side_finds_exact_terms_even_when_vectors_are_useless(self):
        kb = self.make(blind_embed)
        top = kb.search("ZX-9041", k=1, mode="hybrid")[0]
        self.assertIn("ZX-9041", top["text"])

    def test_quota_exhaustion_during_a_call_still_returns_keyword_results(self):
        kb = self.make()

        def exhausted(texts, task_type):
            raise kbmod.EmbeddingQuotaExceeded("daily limit")

        kb.embed_fn = exhausted
        self.assertIn("ZX-9041", kb.search("ZX-9041 refund", k=1)[0]["text"])

    def test_falls_back_to_keywords_when_the_embedding_call_fails(self):
        kb = self.make()

        def broken(texts, task_type):
            raise RuntimeError("quota exhausted")

        kb.embed_fn = broken
        self.assertIn("ZX-9041", kb.search("ZX-9041 refund", k=1, mode="hybrid")[0]["text"])
        with self.assertRaises(RuntimeError):  # vector-only mode has nothing to fall back to
            kb.search("ZX-9041 refund", k=1, mode="vector")

    def test_queries_with_no_shared_words_still_get_vector_results(self):
        kb = self.make()
        query = "क्लिनिक कब खुलता है"  # shares no tokens with the English document
        hybrid = [r["text"] for r in kb.search(query, k=3, mode="hybrid")]
        vector = [r["text"] for r in kb.search(query, k=3, mode="vector")]
        self.assertEqual(hybrid, vector)

    def test_identical_chunks_are_returned_once(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        kb = KnowledgeBase(tmp.name, embed_fn=fake_embed)
        kb.add_document("a.md", "Visiting hours are strict.\n\n" * 5 + "Parking is free.", chunk_size=30, overlap=0)
        for mode in ("hybrid", "vector"):
            texts = [r["text"] for r in kb.search("visiting hours", k=5, mode=mode)]
            self.assertEqual(len(texts), len(set(texts)), mode)

    def test_new_documents_are_found_after_the_index_changed(self):
        kb = self.make()
        self.assertEqual(kb.search("zebra", k=1, mode="hybrid")[0]["text"].count("zebra"), 0)  # builds the keyword index
        kb.add_document("new.md", "The zebra crossing is outside the main gate.", chunk_size=60, overlap=0)
        self.assertIn("zebra", kb.search("zebra", k=1, mode="hybrid")[0]["text"])
        doc_id = kb.list_documents()[-1]["doc_id"]
        kb.delete_document(doc_id)
        self.assertNotIn("zebra", kb.search("zebra", k=1, mode="hybrid")[0]["text"])

    def test_other_processes_documents_are_found_too(self):
        kb = self.make()
        reader = KnowledgeBase(kb.store_dir, embed_fn=fake_embed)  # like the agent
        reader.search("anything", mode="hybrid")
        kb.add_document("late.md", "Quarantine ward access needs badge QW-77.", chunk_size=60, overlap=0)
        self.assertIn("QW-77", reader.search("QW-77", k=1, mode="hybrid")[0]["text"])

    def test_keyword_search_respects_assistant_scope(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        kb = KnowledgeBase(tmp.name, embed_fn=blind_embed)
        kb.add_document("secret.md", "Vault passcode is OMEGA-12.", assistant_id=1)
        kb.add_document("public.md", "Lobby is open all day.", assistant_id=None)
        self.assertEqual([r["filename"] for r in kb.search("OMEGA-12", assistant_id=2, mode="hybrid")], ["public.md"])
        self.assertEqual(kb.search("OMEGA-12", assistant_id=1, k=1, mode="hybrid")[0]["filename"], "secret.md")

    def test_warm_up_prepares_the_index_and_empty_store_is_fine(self):
        kb = self.make()
        kb.warm_up()
        self.assertIn(None, kb._lexical_cache)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        empty = KnowledgeBase(tmp.name, embed_fn=fake_embed)
        empty.warm_up()
        self.assertEqual(empty.search("anything", mode="hybrid"), [])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make().search("x", mode="semantic")


class GeminiRetryTests(unittest.TestCase):
    def setUp(self):
        os.environ["GOOGLE_API_KEY"] = "test"

    def test_rate_limits_are_retried_then_succeed(self):
        from google.api_core import exceptions as gexc
        responses = [gexc.ResourceExhausted("slow down"), gexc.ServiceUnavailable("busy"),
                     {"embedding": [[1.0, 2.0], [3.0, 4.0]]}]

        def fake_embed_content(**kwargs):
            r = responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        with mock.patch("google.generativeai.embed_content", side_effect=fake_embed_content) as call, \
                mock.patch.object(kbmod.time, "sleep") as sleep:
            out = kbmod.gemini_embed(["a", "b"], "retrieval_document")
        self.assertEqual(out.shape, (2, 2))
        self.assertEqual(call.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(call.call_args.kwargs["output_dimensionality"], kbmod.EMBEDDING_DIMENSIONS)

    def test_daily_quota_fails_immediately_with_a_clear_message(self):
        from google.api_core import exceptions as gexc
        message = ("429 You exceeded your current quota. quota_id: \"EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier\" "
                   "quota_value: 1000 retry_delay { seconds: 67357 }")
        with mock.patch("google.generativeai.embed_content", side_effect=gexc.ResourceExhausted(message)) as call, \
                mock.patch.object(kbmod.time, "sleep") as sleep:
            with self.assertRaises(kbmod.EmbeddingQuotaExceeded) as ctx:
                kbmod.gemini_embed(["x"], "retrieval_document")
        self.assertEqual((call.call_count, sleep.call_count), (1, 0))  # no pointless waiting
        self.assertIn("1,000", str(ctx.exception))
        self.assertIn("19 h", str(ctx.exception))
        self.assertIsInstance(ctx.exception, RuntimeError)  # so hybrid search falls back to keywords

    def test_per_minute_limits_wait_for_the_time_google_asks(self):
        from google.api_core import exceptions as gexc
        responses = [gexc.ResourceExhausted("429 quota per minute retry_delay { seconds: 17 }"), {"embedding": [[1.0, 2.0]]}]

        def fake(**kwargs):
            r = responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        with mock.patch("google.generativeai.embed_content", side_effect=fake), mock.patch.object(kbmod.time, "sleep") as sleep:
            kbmod.gemini_embed(["x"], "retrieval_document")
        sleep.assert_called_once_with(17)

    def test_queries_during_a_call_give_up_quickly(self):
        from google.api_core import exceptions as gexc
        with mock.patch("google.generativeai.embed_content", side_effect=gexc.ResourceExhausted("no")) as call, \
                mock.patch.object(kbmod.time, "sleep"):
            with self.assertRaises(gexc.ResourceExhausted):
                kbmod.gemini_embed(["what are the hours"], "retrieval_query")
        self.assertEqual(call.call_count, 2)

    def test_non_retryable_errors_are_raised_immediately(self):
        from google.api_core import exceptions as gexc
        with mock.patch("google.generativeai.embed_content", side_effect=gexc.InvalidArgument("bad model")) as call:
            with self.assertRaises(gexc.InvalidArgument):
                kbmod.gemini_embed(["x"], "retrieval_document")
        self.assertEqual(call.call_count, 1)


class LocalEmbeddingTests(unittest.TestCase):
    """The local model is replaced by a stand-in, so no download is needed."""

    def setUp(self):
        self.seen = []

        class StandIn:
            def embed(inner, texts, batch_size=32):
                self.seen.extend(texts)
                return (np.full(384, len(t), dtype=np.float32) for t in texts)

        patcher = mock.patch.object(kbmod, "_local_model", StandIn())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_queries_get_the_bge_instruction_and_documents_do_not(self):
        out = kbmod.local_embed(["opening hours"], "retrieval_query")
        kbmod.local_embed(["We open at 9 AM."], "retrieval_document")
        self.assertEqual(out.shape, (1, 384))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(self.seen, [kbmod.BGE_QUERY_PREFIX + "opening hours", "We open at 9 AM."])

    def test_provider_switch(self):
        with mock.patch.object(kbmod, "EMBEDDING_PROVIDER", "local"):
            self.assertEqual(kbmod.default_embed(["a", "b"], "retrieval_document").shape, (2, 384))
        with mock.patch.object(kbmod, "EMBEDDING_PROVIDER", "gemini"), \
                mock.patch.object(kbmod, "gemini_embed", return_value=np.ones((1, 768), dtype=np.float32)) as g:
            self.assertEqual(kbmod.default_embed(["a"], "retrieval_query").shape, (1, 768))
            g.assert_called_once()
        with mock.patch.object(kbmod, "EMBEDDING_PROVIDER", "pinecone"):
            with self.assertRaises(ValueError):
                kbmod.default_embed(["a"], "retrieval_query")

    def test_knowledge_base_uses_the_configured_provider_by_default(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(kbmod, "EMBEDDING_PROVIDER", "local"):
            kb = KnowledgeBase(tmp.name)
            kb.add_document("faq.md", "We open at 9 AM.")
            self.assertEqual(len(kb.search("hours", k=1)), 1)
        self.assertIn("We open at 9 AM.", self.seen)


class ModelChangeTests(unittest.TestCase):
    """Vectors from an old embedding model (other size) must not crash a live call."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        old = KnowledgeBase(self.tmp.name, embed_fn=lambda t, _: np.ones((len(t), 768), dtype=np.float32))
        old.add_document("faq.md", "Parking is free for patients.\n\nWe open at 9 AM.")
        self.kb = KnowledgeBase(self.tmp.name, embed_fn=lambda t, _: np.ones((len(t), 384), dtype=np.float32))

    def test_hybrid_falls_back_to_keywords(self):
        results = self.kb.search("is parking free", k=1)
        self.assertIn("Parking", results[0]["text"])

    def test_vector_mode_explains_the_problem(self):
        with self.assertRaises(ValueError) as ctx:
            self.kb.search("is parking free", k=1, mode="vector")
        self.assertIn("re-upload", str(ctx.exception))

    def test_adding_with_the_new_model_is_refused(self):
        with self.assertRaises(ValueError):
            self.kb.add_document("new.md", "Something new.")



class ContextualChunkTests(unittest.TestCase):
    DOC = ("# Clinic FAQ\n\n## Fees\nA specialist consultation costs 800 rupees.\n\n"
           "## Parking\nFree parking for 2 hours.\n\n### Visitors\nVisitors pay.")

    def test_chunks_start_with_their_headings_and_never_cross_a_section(self):
        from rag.knowledge_base import contextual_chunks
        self.assertEqual(contextual_chunks(self.DOC), [
            "Clinic FAQ > Fees\nA specialist consultation costs 800 rupees.",
            "Clinic FAQ > Parking\nFree parking for 2 hours.",
            "Clinic FAQ > Parking > Visitors\nVisitors pay."])

    def test_text_without_headings_is_chunked_as_before(self):
        from rag.knowledge_base import chunk_text, contextual_chunks
        text = "First paragraph about room #4.\n\nSecond paragraph. " * 30
        self.assertEqual(contextual_chunks(text), chunk_text(text))
        self.assertEqual(contextual_chunks("   "), [])


class SourceDiversityTests(unittest.TestCase):
    def build(self, docs):
        from evals.fake_embed import fake_embed
        from rag.knowledge_base import KnowledgeBase
        kb = KnowledgeBase(tempfile.mkdtemp(), embed_fn=fake_embed)
        for name, text in docs:
            kb.add_document(name, text, chunk_size=60, overlap=0)
        return kb

    def test_a_large_document_cannot_take_every_place(self):
        big = "\n\n".join(f"consultation fee for department number {i} is listed here" for i in range(30))
        kb = self.build([("big.txt", big), ("faq.txt", "the specialist consultation fee is 800 rupees")])
        names = [r["filename"] for r in kb.search("consultation fee", k=5)]
        self.assertIn("faq.txt", names)
        self.assertEqual(len(names), 5)

    def test_a_single_document_still_fills_every_place(self):
        text = "\n\n".join(f"consultation fee for department number {i} is listed here" for i in range(30))
        self.assertEqual(len(self.build([("only.txt", text)]).search("consultation fee", k=5)), 5)


if __name__ == "__main__":
    unittest.main()
