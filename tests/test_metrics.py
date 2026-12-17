import sys
from types import ModuleType

import pytest
from langchain_core.documents import Document

from src.metrics import evaluate
from src.metrics.retrieval import ndcg_at_k

GOLD = {
    "queries": [
        {
            "query_id": "q1",
            "query_text": "first?",
            "reference_answer": "The Crown",
            "labels": {"page_1": 1, "page_2": 1, "page_9": 0},
        },
        {
            "query_id": "q2",
            "query_text": "second?",
            "reference_answer": "Grace",
            "labels": {"page_3": 1},
        },
    ]
}


def page(number: int) -> Document:
    return Document(page_content=f"text {number}", metadata={"page": number})


@pytest.fixture(autouse=True)
def gold(monkeypatch):
    monkeypatch.setattr(evaluate, "golden", GOLD)


@pytest.fixture
def judge(monkeypatch):
    """Stand-in for src.metrics.generation, which needs an API key to import."""
    module = ModuleType("src.metrics.generation")
    module.evaluate_faithfulness = lambda answer, context: {"faithful": False, "score": 0.5}
    module.evaluate_relevance = lambda question, answer: {"score": 1.0}
    module.hallucination_rate = lambda rows: sum(not r["faithful"] for r in rows) / len(rows)
    monkeypatch.setitem(sys.modules, "src.metrics.generation", module)
    return module


def answer_row(answer: str, reference: str) -> dict:
    return {
        "query_id": "q",
        "question": "?",
        "reference": reference,
        "context": "",
        "answer": answer,
    }


class TestNdcg:
    def test_missed_relevant_items_lower_the_score(self):
        assert ndcg_at_k([1.0, 0.0], k=6, n_relevant=3) == pytest.approx(0.469, abs=0.001)

    def test_perfect_and_empty_rankings(self):
        assert ndcg_at_k([1.0, 1.0, 0.0], k=3, n_relevant=2) == pytest.approx(1.0)
        assert ndcg_at_k([], k=3, n_relevant=2) == 0.0
        assert ndcg_at_k([0.0], k=3, n_relevant=0) == 0.0


class TestEvaluateRetrieval:
    def test_averages_scores_and_counts_each_page_once(self):
        results = {"first?": [page(9), page(9), page(1)], "second?": [page(3)]}
        summary = evaluate.evaluate_retrieval(lambda q, k: results[q][:k], k=3)
        assert summary["recall"] == pytest.approx(0.75)
        assert summary["mrr"] == pytest.approx(0.75)

    def test_retriever_that_finds_nothing_scores_zero(self):
        summary = evaluate.evaluate_retrieval(lambda q, k: [], k=3)
        assert summary == {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}


class TestEvaluateGeneration:
    def test_answers_every_question_from_retrieved_context(self):
        answers = evaluate.answer_questions(
            lambda q, k: [page(1), page(2)][:k],
            lambda query, context_chunks: f"{query} {len(context_chunks)}",
            k=2,
        )
        assert [row["answer"] for row in answers] == ["first? 2", "second? 2"]
        assert answers[0]["context"] == "text 1\ntext 2"
        assert answers[0]["reference"] == "The Crown"

    def test_token_f1_ignores_case_articles_and_punctuation(self):
        assert evaluate.token_f1("the crown.", "The Crown") == 1.0
        assert evaluate.token_f1("Doyle", "Kenny") == 0.0

    def test_unknown_answers_are_not_judged(self, judge):
        rows = [answer_row("The Crown.", "The Crown"), answer_row("I do not know.", "Grace")]
        summary = evaluate.evaluate_generation(rows)
        assert summary["token_f1"] == 0.5
        assert (summary["unknown"], summary["judged"]) == (1, 1)
        assert summary["faithfulness"] == 0.5
        assert summary["hallucination_rate"] == 1.0

    def test_judge_errors_are_skipped(self, judge):
        def fail(question, answer):
            raise ValueError("bad JSON")

        judge.evaluate_relevance = fail
        summary = evaluate.evaluate_generation([answer_row("Grace", "Grace")])
        assert summary == {"token_f1": 1.0, "unknown": 0, "judged": 0}

    def test_empty_answers_raise(self):
        with pytest.raises(ValueError):
            evaluate.evaluate_generation([])
