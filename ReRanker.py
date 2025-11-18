from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank_documents(self, query: str, retrieved_docs: list[str], top_k=3) -> list[str]:
        # Create pairs of (query, document)
        pairs = [[query, doc] for doc in retrieved_docs]
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Sort documents by score descending
        doc_score_pairs = list(zip(retrieved_docs, scores))
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
        
        return [doc for doc, score in doc_score_pairs[:top_k]]