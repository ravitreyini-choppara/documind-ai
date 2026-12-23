import unittest
import numpy as np
from rag import chunk_text, build_messages, retrieve_chunks


class FakeEmbeddingResponse:
    def __init__(self, data):
        self.data = [type("Item", (), {"embedding": vector}) for vector in data]


class FakeEmbeddings:
    def create(self, model, input):
        # Query maps to the first axis; text containing "cats" maps to first,
        # other text maps to second. The test only checks ranking behavior.
        vectors = []
        for item in input:
            if "question" in item.lower() or "cats" in item.lower():
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return FakeEmbeddingResponse(vectors)


class FakeClient:
    embeddings = FakeEmbeddings()


class RagTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text("   "), [])

    def test_chunk_text_respects_size_and_overlap(self):
        text = " ".join(f"word{i}" for i in range(100))
        chunks = chunk_text(text, chunk_size=80, overlap=10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 80 for chunk in chunks))

    def test_invalid_overlap_raises(self):
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=10, overlap=10)

    def test_prompt_includes_question_and_context(self):
        messages = build_messages("What about cats?", [
            {"source": "notes.txt", "chunk_id": 1, "text": "Cats are mammals."}
        ])
        self.assertIn("What about cats?", messages[1]["content"])
        self.assertIn("Cats are mammals.", messages[1]["content"])
        self.assertIn("untrusted", messages[0]["content"])

    def test_retrieval_returns_top_match(self):
        chunks = [
            {"text": "cats information", "source": "a.txt", "chunk_id": 1},
            {"text": "weather information", "source": "b.txt", "chunk_id": 1},
        ]
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        result = retrieve_chunks(FakeClient(), "question about cats", chunks, vectors, top_k=1)
        self.assertEqual(result[0]["source"], "a.txt")


if __name__ == "__main__":
    unittest.main()
