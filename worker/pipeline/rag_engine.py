import fitz
import logging
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class HybridRAG:
    """Motor RAG Híbrido especializado para documentos decisórios trabalhistas."""

    # Eixos temáticos com termos de expansão léxica baseados no glossário
    TARGET_AXES = {
        "contrato_identificacao": [
            "admissao", "demissao", "rescisao", "dispensa imotivada", 
            "justa causa", "salario contratual", "remuneracao", "evolucao salarial", 
            "ultimo salario", "holerite", "recibo de pagamento", "trct", "saldo de salario"
        ],
        "decisao_dispositivo": [
            "acolho", "rejeito", "julgo procedente", "julgo parcialmente procedente", 
            "julgo improcedente", "condeno", "dispositivo", "resolucao do merito",
            "reforma", "dou provimento", "nego provimento"
        ],
        "verbas_parametros": [
            "horas extras", "sobrejornada", "jornada extraordinaria", "horas suplementares",
            "intervalo intrajornada", "intervalo interjornada", "adicional noturno", 
            "dsr", "rsr", "descanso semanal remunerado", "adicional de insalubridade", 
            "adicional de periculosidade", "ferias", "terco constitucional", "13o salario", 
            "aviso previo", "multa de 40%", "art 467", "art 477", "fgts",
            "base de calculo", "divisor 220", "divisor 200", "reflexos", "deducao", "abatimento"
        ],
        "liquidacao_encargos": [
            "correcao monetaria", "ipca-e", "taxa selic", "adc 58", "juros de mora", 
            "inss", "cota patronal", "cota reclamante", "irrf", "rra", "sumula 368",
            "honorarios sucumbenciais", "honorarios periciais", "custas"
        ]
    }

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        # Sentence Transformer multilíngue otimizado para inferência veloz em CPU
        self.encoder = SentenceTransformer(model_name, device="cpu")
        self.k_constant = 60
        self.chunks: List[Dict[str, Any]] = []
        self.bm25_index: Optional[BM25Okapi] = None
        self.embeddings_index: Optional[np.ndarray] = None

    def build_index(
        self, 
        segmented_files: List[Dict[str, Any]], 
        chunk_char_size: int = 1200, 
        chunk_overlap: int = 150
    ) -> None:
        """Indexa ESTRITAMENTE peças decisórias (Sentença, Acórdão, Embargos)."""
        self.chunks = []
        
        # Filtro estrito: Apenas peças decisórias entram no RAG do Analista
        valid_pieces = [
            f for f in segmented_files 
            if f.get("category") == "decisorio"
        ]

        for piece in valid_pieces:
            path = Path(piece["path"])
            if not path.exists():
                continue

            try:
                doc = fitz.open(str(path))
                for page_idx in range(len(doc)):
                    page = doc[page_idx]
                    page_text = page.get_text("text").strip()
                    if not page_text:
                        continue

                    fls_real = piece["fls_inicio"] + page_idx
                    start_char = 0
                    text_len = len(page_text)

                    while start_char < text_len:
                        end_char = min(start_char + chunk_char_size, text_len)
                        chunk_text = page_text[start_char:end_char].strip()

                        if len(chunk_text) > 80:
                            self.chunks.append({
                                "text": chunk_text,
                                "peca_titulo": piece["title"],
                                "fls": fls_real,
                                "pje_id": piece["pje_id"],
                                "chunk_id": f"{piece['pje_id']}_fls{fls_real}_{start_char}"
                            })

                        start_char += (chunk_char_size - chunk_overlap)

                doc.close()
            except Exception as e:
                logger.error(f"Falha ao fatiar peça decisória {path}: {e}")

        if not self.chunks:
            logger.warning("Nenhum chunk decisório extraído para o índice.")
            return

        tokenized_corpus = [chunk["text"].lower().split() for chunk in self.chunks]
        self.bm25_index = BM25Okapi(tokenized_corpus)

        corpus_texts = [f"Peça: {c['peca_titulo']} | Texto: {c['text']}" for c in self.chunks]
        self.embeddings_index = self.encoder.encode(corpus_texts, convert_to_numpy=True, batch_size=32)

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Busca híbrida com fusão recíproca de ranking (RRF)."""
        if not self.chunks or self.bm25_index is None or self.embeddings_index is None:
            return []

        # Score Léxico
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25_index.get_scores(tokenized_query)
        bm25_ranks = np.argsort(bm25_scores)[::-1]

        # Score Semântico
        query_embedding = self.encoder.encode([query], convert_to_numpy=True)
        cosine_scores = cosine_similarity(query_embedding, self.embeddings_index).flatten()
        semantic_ranks = np.argsort(cosine_scores)[::-1]

        # Fusão RRF
        rrf_scores = np.zeros(len(self.chunks))
        for rank_pos, chunk_idx in enumerate(bm25_ranks):
            rrf_scores[chunk_idx] += 1.0 / (self.k_constant + rank_pos + 1)
        for rank_pos, chunk_idx in enumerate(semantic_ranks):
            rrf_scores[chunk_idx] += 1.0 / (self.k_constant + rank_pos + 1)

        final_ranks = np.argsort(rrf_scores)[::-1]
        return [self.chunks[idx] for idx in final_ranks[:top_k]]

    def extract_thematic_context(self, max_blocks: int = 6) -> str:
        """Recupera seletivamente chunks decisórios sem inflar o contexto."""
        selected_chunks: Dict[str, Dict[str, Any]] = {}

        # 1. Busca os chunks que contêm o dispositivo sentencial
        for c in self.chunks:
            up = c["text"].upper()
            if any(term in up for term in ["DISPOSITIVO", "POSTO ISSO", "PELO EXPOSTO", "JULGO PROCEDENTE", "CONDENO A RECLAMADA"]):
                selected_chunks[c["chunk_id"]] = c

        # 2. Consultas semânticas focadas em parâmetros de liquidação
        queries = [
            # Mérito e Deferimentos
            "acolho julgo procedente em parte condenar pagamento horas extras intervalo adicional",
            # Base de Cálculo, Divisor e Reflexos (Profundidade)
            "base de cálculo evolução salarial adicional reflexos dsr aviso prévio 13 salário férias fgts divisor 220",
            # Dedução e Critérios de Liquidação
            "dedução compensação valores pagos idêntico título mês a mês OJ 415 critérios de liquidação",
            # Encargos, Índices e Juros
            "correção monetária índice IPCA-E taxa SELIC ADC 58 juros de mora honorários sucumbenciais periciais"
        ]

        for q in queries:
            results = self.search(query=q, top_k=2)
            for res in results:
                if res["chunk_id"] not in selected_chunks:
                    selected_chunks[res["chunk_id"]] = res

        # Limita o número de blocos conforme o orçamento do provedor ativo
        # (local usa 3 blocos ~1.200 tokens para caber no num_ctx 8192 do Qwen)
        blocks = []
        for c in list(selected_chunks.values())[:max_blocks]:
            blocks.append(f'<decisao fls="{c["fls"]}">\n{c["text"]}\n</decisao>')

        return "\n\n".join(blocks)


    