"""Retrieval: the chunks sent to the model must contain the answer.

If retrieval misses, the model cannot answer from the documents. The failure
then shows up somewhere else: as a missing key fact, a wrong refusal, or a
low judge score, and the cause is hidden. These tests check the retriever on
its own, before any model is involved.

No model call: only the embedding model runs, so the results are the same in
every LLM_MODE and every run.
"""
import pytest

from app.retriever import TOP_K, Retriever
from tests.helpers.facts import has_fact, load_golden

pytestmark = pytest.mark.retrieval

CASES = load_golden("answerable") + load_golden("paraphrase")


@pytest.fixture(scope="module")
def retriever():
    return Retriever(["data/kb"])


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_retrieved_chunks_contain_the_expected_facts(retriever, case):
    chunks = retriever.search(case["question"])
    assert len(chunks) == TOP_K
    retrieved = " ".join(chunk.text for chunk in chunks)
    sources = [chunk.id for chunk in chunks]
    for fact in case["expected_facts"]:
        assert has_fact(retrieved, fact), f"Fact {fact!r} is not in the top {TOP_K} chunks: {sources}"
