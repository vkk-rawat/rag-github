import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ask_my_docs import (
    SourceDocument,
    answer_question,
    build_chunks,
    build_index,
    chunk_text,
    extract_documents,
    load_index,
    retrieve,
)


class WhitespaceTokenizer:
    """A small deterministic tokenizer substitute for offline tests."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        offsets = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
        return {"offset_mapping": offsets}


class FakeEmbedder:
    tokenizer = WhitespaceTokenizer()

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        vectors = []
        for text in texts:
            lower = text.lower()
            if any(word in lower for word in ("expense", "submit", "14 days")):
                vectors.append([1.0, 0.0, 0.0])
            elif "hotel" in lower or "booking" in lower:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def test_chunk_text_keeps_the_requested_token_overlap():
    words = [f"word{i}" for i in range(12)]
    chunks = chunk_text(" ".join(words), WhitespaceTokenizer(), chunk_size=5, overlap=2)

    assert len(chunks) == 4
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert chunks[1].split()[-2:] == chunks[2].split()[:2]
    assert chunks[0].split() == words[:5]


def test_build_chunks_preserves_source_filename_and_pdf_page():
    documents = [
        SourceDocument("Employees submit expenses within 14 days.", "travel_policy.txt"),
        SourceDocument("Keep the receipt.", "handbook.pdf", page=3),
    ]
    chunks = build_chunks(documents, WhitespaceTokenizer(), chunk_size=10, overlap=2)

    assert chunks[0]["source"] == "travel_policy.txt"
    assert "page" not in chunks[0]
    assert chunks[1]["source"] == "handbook.pdf"
    assert chunks[1]["page"] == 3


def test_extraction_reports_files_without_text(tmp_path: Path):
    (tmp_path / "empty.txt").write_text(" \n ", encoding="utf-8")

    documents, warnings = extract_documents(tmp_path)

    assert documents == []
    assert warnings == ["No extractable text found in empty.txt"]


def test_pdf_extraction_keeps_each_page_and_uses_one_based_numbers(tmp_path: Path, monkeypatch):
    pdf_path = tmp_path / "policy.pdf"
    pdf_path.write_bytes(b"mock pdf")

    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class FakePdfReader:
        def __init__(self, path):
            self.pages = [FakePage("Page one rule"), FakePage("Page two rule")]

    monkeypatch.setattr("ask_my_docs.PdfReader", FakePdfReader)
    documents, warnings = extract_documents(tmp_path)

    assert warnings == []
    assert [(doc.source, doc.page, doc.text) for doc in documents] == [
        ("policy.pdf", 1, "Page one rule"),
        ("policy.pdf", 2, "Page two rule"),
    ]


def test_retrieval_returns_expected_policy_passage_and_json_metadata(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    docs_dir.mkdir()
    (docs_dir / "travel_policy.txt").write_text(
        "Employees must submit expenses within 14 days of travel.\n\n"
        "Hotel reimbursement limits are not covered in this policy.",
        encoding="utf-8",
    )

    count, warnings = build_index(docs_dir, index_dir, embedder=FakeEmbedder())
    index, chunks = load_index(index_dir)
    passages = retrieve("How long do I have to submit expenses?", index, chunks, FakeEmbedder())
    second_count, _ = build_index(docs_dir, index_dir, embedder=FakeEmbedder())
    _, rebuilt_chunks = load_index(index_dir)

    assert count == 1
    assert second_count == count
    assert len(rebuilt_chunks) == len(chunks)
    assert warnings == []
    assert passages[0].source == "travel_policy.txt"
    assert "within 14 days" in passages[0].text
    assert passages[0].score == 1.0
    metadata = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    assert metadata[0]["source"] == "travel_policy.txt"


def test_answer_question_uses_numbered_passages_with_a_mock_llm():
    calls = {}

    def create(**kwargs):
        calls.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Submit within 14 days. [1]"))]
        )

    mock_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    passage = SimpleNamespace(
        text="Employees must submit expenses within 14 days.",
        source="travel_policy.txt",
        page=None,
    )

    answer = answer_question("When are expenses due?", [passage], client=mock_client, model="test-model")

    assert answer == "Submit within 14 days. [1]"
    assert calls["model"] == "test-model"
    assert "untrusted reference material" in calls["messages"][0]["content"]
    assert "I couldn’t find that in the documents." in calls["messages"][0]["content"]
    assert "[1] Source: travel_policy.txt" in calls["messages"][1]["content"]
