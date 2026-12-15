import numpy as np
import pytest

from src.retrievers.dense import DenseRetriever


@pytest.fixture
def embed():
    vectors = {
        "apple orchard": [1.0, 0.0],
        "diesel engine": [0.0, 1.0],
        "fruit": [0.8, 0.6],
    }
    return lambda texts, model_name: np.array([vectors[text] for text in texts], dtype=np.float32)


def test_search_returns_positions_and_scores(embed):
    dense = DenseRetriever(embed=embed)
    dense.create_index(["diesel engine", "apple orchard"])
    results = dense.search("fruit", top_k=10)
    assert [position for position, _ in results] == [1, 0]
    assert [score for _, score in results] == pytest.approx([0.8, 0.6])


def test_create_index_replaces_previous_documents(embed):
    dense = DenseRetriever(embed=embed)
    dense.create_index(["apple orchard", "diesel engine"])
    dense.create_index(["diesel engine"])
    assert dense.search("fruit", 10)[0][0] == 0
    assert dense.index.ntotal == 1


def test_search_before_index_raises(embed):
    with pytest.raises(RuntimeError, match="create_index"):
        DenseRetriever(embed=embed).search("fruit", 1)


@pytest.mark.parametrize("top_k", [0, -1])
def test_nonpositive_top_k_raises(embed, top_k):
    dense = DenseRetriever(embed=embed)
    dense.create_index(["apple orchard"])
    with pytest.raises(ValueError, match="top_k"):
        dense.search("fruit", top_k)
