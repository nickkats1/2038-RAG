import numpy as np
import pytest
from langchain_core.documents import Document

from src.retrievers.bm25 import Bm25Retriever
from src.retrievers.dense import DenseRetriever
from src.retrievers.hybrid import HybridRetriever


def embed(texts, model_name):
    vectors = {"apple orchard": [1.0, 0.0], "diesel engine": [0.0, 1.0],
               "fruit": [0.9, 0.1], "diesel": [0.0, 1.0]}
    return np.array([vectors[text] for text in texts], dtype=np.float32)


def test_hybrid_maintains_document_positions_across_batches():
    first = Document(page_content="apple orchard", metadata={"page": 2})
    second = Document(page_content="diesel engine", metadata={"page": 5})
    hybrid = HybridRetriever(dense=DenseRetriever(embed=embed))
    assert hybrid.retrieve("fruit", 2) == []
    hybrid.add_documents([first])
    hybrid.add_documents([])
    hybrid.add_documents([second])
    assert hybrid.retrieve("fruit", 1) == [first]
    assert hybrid.retrieve("diesel", 1) == [second]
    assert hybrid.retrieve("fruit", 0) == []


def test_hybrid_with_prebuilt_indexes_uses_explicit_document_order():
    documents = [Document(page_content="diesel engine"), Document(page_content="apple orchard")]
    bm25 = Bm25Retriever()
    bm25.add_documents(documents)
    dense = DenseRetriever(embed=embed)
    dense.create_index([doc.page_content for doc in documents])
    hybrid = HybridRetriever(bm25=bm25, dense=dense, documents=documents)
    assert hybrid.retrieve("fruit", 1) == [documents[1]]


def test_hybrid_rejects_missing_or_wrong_size_corpus_for_prebuilt_dense():
    dense = DenseRetriever(embed=embed)
    dense.create_index(["apple orchard"])
    with pytest.raises(ValueError, match="documents"):
        HybridRetriever(dense=dense)
    with pytest.raises(ValueError, match="documents"):
        HybridRetriever(dense=dense, documents=[])


def test_hybrid_rejects_inconsistent_prebuilt_corpora():
    documents = [Document(page_content="apple orchard"), Document(page_content="diesel engine")]
    dense = DenseRetriever(embed=embed)
    dense.create_index([doc.page_content for doc in documents])
    with pytest.raises(ValueError, match="BM25 corpus"):
        HybridRetriever(dense=dense, documents=documents)

    bm25 = Bm25Retriever()
    bm25.add_documents(documents[::-1])
    with pytest.raises(ValueError, match="BM25 corpus"):
        HybridRetriever(bm25=bm25, dense=dense, documents=documents)

    with pytest.raises(ValueError, match="dense index"):
        HybridRetriever(bm25=bm25, documents=documents[::-1])


def test_disabled_dense_retrieval_does_not_embed_query():
    document = Document(page_content="apple orchard")
    hybrid = HybridRetriever(dense=DenseRetriever(embed=embed), dense_weight=0)
    hybrid.add_documents([document])
    assert hybrid.retrieve("apple", 1) == [document]
