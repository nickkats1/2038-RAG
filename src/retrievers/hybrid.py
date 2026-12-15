from src.retrievers.bm25 import Bm25Retriever
from src.retrievers.dense import DenseRetriever
from src.data_utils import document_key


class HybridRetriever:
    def __init__(
        self,
        bm25=None,
        dense=None,
        bm25_weight=0.1,
        dense_weight=0.6,
        candidates=40,
        rrf_k=60,
        documents=None,
    ):
        self.bm25 = bm25 if bm25 is not None else Bm25Retriever()
        self.dense = dense if dense is not None else DenseRetriever()
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.documents = list(documents) if documents is not None else []
        if self.dense.index is not None and self.dense.index.ntotal != len(self.documents):
            raise ValueError("documents must match the prebuilt dense index in length")
        if self.documents and self.dense.index is None:
            raise ValueError("documents require a prebuilt dense index")
        if self.bm25.documents != self.documents:
            raise ValueError("documents must match the BM25 corpus in order and content")

    def add_documents(self, documents):
        if not documents:
            return
        all_documents = [*self.documents, *documents]
        self.dense.create_index([doc.page_content for doc in all_documents])
        self.bm25.add_documents(documents)
        self.documents = all_documents

    def retrieve(self, query, top_k):
        if top_k < 1:
            return []

        dense_ranking = []
        if self.dense_weight > 0 and self.dense.index is not None and self.candidates > 0:
            dense_ranking = [
                self.documents[position]
                for position, _score in self.dense.search(query, top_k=self.candidates)
            ]
        bm25_ranking = []
        if self.bm25_weight > 0:
            bm25_ranking = self.bm25.retrieve(query, top_k=self.candidates)
        rankings = [
            (bm25_ranking, self.bm25_weight),
            (dense_ranking, self.dense_weight),
        ]

        scores = {}
        documents = {}

        for ranking, weight in rankings:
            if weight <= 0:
                continue

            for rank, doc in enumerate(ranking, start=1):
                key = document_key(doc)
                documents[key] = doc
                scores[key] = (
                    scores.get(key, 0.0)
                    + weight / (self.rrf_k + rank)
                )

        ranked_ids = sorted(scores, key=scores.get, reverse=True)
        return [documents[key] for key in ranked_ids[:top_k]]
