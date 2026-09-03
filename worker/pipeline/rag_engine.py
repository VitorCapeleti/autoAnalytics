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
        chunk_overlap: int = 200
    ) -> None:
        """
        Fatia e indexa exclusivamente peças DECISÓRIAS e CONTRATUAIS.
        Aplica Bypass de BERT obrigatório em anexos tabulares.
        """
        self.chunks = []
        
        # Filtra documentos elegíveis (descarta TABULARES do índice RAG)
        valid_pieces = [
            f for f in segmented_files 
            if f.get("category") in ("decisorio", "contratual")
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

                    # Folha absoluta no PDF master do processo
                    fls_real = piece["fls_inicio"] + page_idx

                    # Chunking via janela deslizante com sobreposição (evita quebra de sentenças)
                    start_char = 0
                    text_len = len(page_text)

                    while start_char < text_len:
                        end_char = min(start_char + chunk_char_size, text_len)
                        chunk_text = page_text[start_char:end_char].strip()

                        if len(chunk_text) > 80:  # Descarta fragmentos ruidosos
                            self.chunks.append({
                                "text": chunk_text,
                                "peca_titulo": piece["title"],
                                "categoria": piece["category"],
                                "fls": fls_real,
                                "pje_id": piece["pje_id"],
                                "data": piece["data"],
                                "chunk_id": f"{piece['pje_id']}_fls{fls_real}_{start_char}"
                            })

                        start_char += (chunk_char_size - chunk_overlap)

                doc.close()
            except Exception as e:
                logger.error(f"Falha ao fatiar peça {path}: {e}")

        if not self.chunks:
            logger.warning("Nenhum chunk válido extraído para o índice.")
            return

        # 1. Indexação Léxica (BM25)
        tokenized_corpus = [chunk["text"].lower().split() for chunk in self.chunks]
        self.bm25_index = BM25Okapi(tokenized_corpus)

        # 2. Indexação Semântica (Dense Vectors)
        corpus_texts = [
            f"Peça: {c['peca_titulo']} | Conteúdo: {c['text']}" 
            for c in self.chunks
        ]
        self.embeddings_index = self.encoder.encode(
            corpus_texts, 
            convert_to_numpy=True, 
            show_progress_bar=False, 
            batch_size=32
        )
        
        logger.info(f"Índice RAG consolidado: {len(self.chunks)} chunks mapeados com rastreabilidade total.")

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

    def extract_thematic_context(self) -> str:
        """
        Executa queries em linguagem natural otimizadas para Dense + BM25,
        garantindo captura prioritária do Dispositivo e Dados Contratuais.
        """
        targeted_queries = [
            # 1. Dispositivo e Mérito (Núcleo Decisório)
            "Dispositivo da sentença acolho julgo procedente em parte condenar a reclamada",
            # 2. Dados Contratuais e Remuneração
            "Admissão demissão modalidade da rescisão último salário evolução salarial cargo função",
            # 3. Horas Extras e Jornada (Gatilho de Liquidação)
            "Condenação horas extras jornada de trabalho intervalo intrajornada adicional noturno base de cálculo",
            # 4. Liquidação, Juros e Encargos
            "Critérios de liquidação juros de mora correção monetária ADC 58 índice IPCA-E taxa SELIC honorários"
        ]

        selected_chunks: Dict[str, Dict[str, Any]] = {}

        # 1. Busca prioritária de chunks com âncoras explícitas de DISPOSITIVO
        for c in self.chunks:
            upper_text = c["text"].upper()
            if "DISPOSITIVO" in upper_text or "POSTO ISSO" in upper_text or "PELO EXPOSTO" in upper_text:
                if "JULGO" in upper_text or "CONDENO" in upper_text:
                    selected_chunks[c["chunk_id"]] = c

        # 2. Busca Híbrida Semântica
        for query in targeted_queries:
            results = self.search(query=query, top_k=2)
            for res in results:
                cid = res["chunk_id"]
                if cid not in selected_chunks:
                    selected_chunks[cid] = res

        # 3. Formatação compacta e estruturada com tags XML (melhor compreensão pelo Qwen)
        context_blocks = []
        for c in selected_chunks.values():
            block = (
                f'<documento peca="{c["peca_titulo"]}" id="{c["pje_id"]}" fls="{c["fls"]}">\n'
                f'{c["text"]}\n'
                f'</documento>'
            )
            context_blocks.append(block)

        return "\n\n".join(context_blocks)