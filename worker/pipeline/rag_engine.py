import fitz
import logging
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

class HybridRAG:
    def __init__(self, model_name: str = "neuralmind/bert-base-portuguese-cased"):
        # Modelo otimizado via CPU (conforme Dockerfile)
        self.encoder = SentenceTransformer(model_name, device="cpu")
        self.k_constant = 60
        self.chunks = []
        self.bm25_index = None
        self.embeddings_index = None

    def build_index(self, pdf_paths: List[Path], chunk_size: int = 1500) -> None:
        """Fatia os documentos e constrói os índices Léxico e Semântico em memória."""
        self.chunks = []
        for path in pdf_paths:
            try:
                doc = fitz.open(str(path))
                for page in doc:
                    text = page.get_text("text").strip()
                    if text:
                        # Chunking simplificado. Em produção, usar overlap.
                        self.chunks.append({"source": path.name, "page": page.number, "text": text[:chunk_size]})
                doc.close()
            except Exception as e:
                logger.error(f"Erro ao fatiar {path}: {e}")

        if not self.chunks:
            return

        # 1. Índice Léxico (BM25)
        tokenized_corpus = [chunk["text"].lower().split() for chunk in self.chunks]
        self.bm25_index = BM25Okapi(tokenized_corpus)

        # 2. Índice Semântico (Vetor Denso)
        corpus_texts = [chunk["text"] for chunk in self.chunks]
        self.embeddings_index = self.encoder.encode(corpus_texts, convert_to_numpy=True)
        
        logger.info(f"Índice RAG construído: {len(self.chunks)} chunks mapeados.")

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """Executa busca paralela e aplica o algoritmo RRF para unificação."""
        if not self.chunks:
            return []

        # 1. Score Léxico
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25_index.get_scores(tokenized_query)
        bm25_ranks = np.argsort(bm25_scores)[::-1]

        # 2. Score Semântico
        query_embedding = self.encoder.encode([query], convert_to_numpy=True)
        cosine_scores = cosine_similarity(query_embedding, self.embeddings_index).flatten()
        semantic_ranks = np.argsort(cosine_scores)[::-1]

        # 3. Fusão RRF
        rrf_scores = np.zeros(len(self.chunks))
        
        for rank_pos, chunk_idx in enumerate(bm25_ranks):
            rrf_scores[chunk_idx] += 1.0 / (self.k_constant + rank_pos + 1)
            
        for rank_pos, chunk_idx in enumerate(semantic_ranks):
            rrf_scores[chunk_idx] += 1.0 / (self.k_constant + rank_pos + 1)

        # Ordena pelo score final do RRF
        final_ranks = np.argsort(rrf_scores)[::-1]
        
        return [self.chunks[idx] for idx in final_ranks[:top_k]]