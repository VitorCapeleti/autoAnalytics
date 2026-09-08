import os
import time
import shutil
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import fitz

from database.repository import ProcessRepository
from storage.minio_manager import MinioManager
from pipeline.pdf_segmenter import PdfSegmenter, DocumentCategory
from pipeline.rag_engine import HybridRAG
from pipeline.preamble_harvester import PreambleHarvester
from agents.analyst import AnalystAgent
from agents.typist import TypistAgent

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    def __init__(self):
        self.repo = ProcessRepository()
        self.storage = MinioManager()
        self.segmenter = PdfSegmenter()
        self.rag = HybridRAG()
        self.analyst = AnalystAgent()
        self.typist = TypistAgent()

        env_tmp_dir = os.getenv("LEXCALC_TMP_DIR", "/dados_processos/tmp_lexcalc")
        self.tmp_dir = Path(env_tmp_dir)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.execution_mode = os.getenv("EXECUTION_MODE", "production").lower()
        self.max_tabular_pages = int(os.getenv("MAX_TABULAR_PAGES", "15"))

        logger.info(
            f"PipelineOrchestrator pronto | Modo: {self.execution_mode.upper()} | "
            f"TMP: {self.tmp_dir.absolute()}"
        )

    def run_worker_loop(self, stop_event: Optional[Any] = None) -> None:
        """Loop contínuo de consumo atômico via SELECT ... FOR UPDATE SKIP LOCKED."""
        logger.info("Worker loop de liquidação processual trabalhista iniciado.")
        
        while stop_event is None or not stop_event.is_set():
            try:
                record = self.repo.consume_next_pending()
                if not record:
                    time.sleep(3)
                    continue

                process_num, object_key = record
                logger.info(f"[JOB START] Iniciando processamento do processo {process_num}")
                self._process_document(process_num, object_key)

            except Exception as e:
                logger.error(f"Exceção no ciclo transacional do worker: {e}", exc_info=True)
                time.sleep(3)

    def _process_document(self, process_num: str, object_key: str) -> None:
        """Fluxo integrado de extração, RAG, inferência analítica e digitação contábil."""
        local_pdf_path = self.tmp_dir / f"{process_num}.pdf"
        process_work_dir = self.tmp_dir / process_num
        s3_base_prefix = f"processo_{process_num}"

        try:
            process_work_dir.mkdir(parents=True, exist_ok=True)

            # 1. Download do PDF master dos autos a partir do S3
            logger.info(f"Baixando {object_key} do MinIO...")
            self.storage.download_file(object_key, local_pdf_path)

            # 2. Segmentação por TOC / Fallback Geométrico com metadados do PJe
            segments: List[Dict[str, Any]] = self.segmenter.segment_by_toc(local_pdf_path, process_work_dir)
            if not segments:
                raise ValueError(f"Segmentação vazia: nenhuma peça válida extraída de {process_num}.")

            # Localiza a peça decisória principal (Sentença) para captura do relatório de fatos
            sentenca_path: Optional[str] = None
            for s in segments:
                if s.get("category") == DocumentCategory.DECISORIO.value and "sentenca" in s["title"].lower():
                    sentenca_path = s["path"]
                    break

            # 3. Extração Determinística de Metadados Cadastrais (Capa dos Autos + Sentença)
            logger.info("Executando extração determinística de metadados cadastrais...")
            pre_metadata = PreambleHarvester.harvest(str(local_pdf_path), sentenca_path)

            sentenca_continua = ""
            if sentenca_path and Path(sentenca_path).exists():
                try:
                    doc_sent = fitz.open(sentenca_path)
                    # Lê os últimos 60% da sentença (onde ficam mérito, liquidação e dispositivo)
                    total_p = len(doc_sent)
                    start_p = max(0, int(total_p * 0.35))
                    for p_no in range(start_p, total_p):
                        sentenca_continua += doc_sent[p_no].get_text("text") + "\n"
                    doc_sent.close()
                    # Limita a 8.000 caracteres para manter a janela de contexto segura
                    sentenca_continua = sentenca_continua[-8000:].strip()
                except Exception as e:
                    logger.error(f"Erro ao extrair fluxo contínuo da sentença: {e}")

            # Fallback de preâmbulo textual diretamente pelo segmenter se necessário
            doc_master = fitz.open(str(local_pdf_path))
            preambulo_texto = self.segmenter.extract_preamble_metadata(doc_master)
            doc_master.close()

            # 4. Indexação RAG Híbrido (Exclusivo para DECISÓRIO e CONTRATUAL - Bypass de BERT em TABULARES)
            logger.info("Indexando peças processuais no RAG Híbrido (BM25 + MiniLM)...")
            self.rag.build_index(segments)
            context_rag = self.rag.extract_thematic_context()

            # Contexto Consolidado de Alta Densidade
            context = (
                f"{preambulo_texto}\n\n"
                f"<sentenca_merito_dispositivo>\n{sentenca_continua}\n</sentenca_merito_dispositivo>\n\n"
                f"=== EIXOS COMPLEMENTARES (RAG HÍBRIDO) ===\n\n{context_rag}"
            )
            if not context.strip():
                logger.warning(f"Contexto RAG vazio para {process_num}. Acionando fallback textual básico.")
                context = f"Não foi possível extrair fundamentação jurídica via RAG para o processo {process_num}."

            # 5. Agente Analista: Inferência e Geração do Resumo (.docx)
            logger.info(f"Acionando AnalystAgent ({self.execution_mode})...")
            analysis_data = self.analyst.analyze(
                context=context, 
                process_num=process_num, 
                mode=self.execution_mode,
                pre_meta=pre_metadata
            )

            # Geração e persistência do documento corporativo
            report_path = self.analyst.generate_report(analysis_data, process_num, process_work_dir)
            self.storage.upload_file(f"{s3_base_prefix}/{report_path.name}", report_path)
            logger.info(f"Relatório persistido com sucesso: {s3_base_prefix}/{report_path.name}")

            # 6. Agente Digitador: Bypass de BERT para Dados Tabulares (Acionamento Condicional)
            if analysis_data.get("requer_digitacao"):
                logger.info(f"Processo {process_num} requer apuração contábil. Acionando TypistAgent...")
                self._execute_typist_flow(segments, process_num, process_work_dir, s3_base_prefix)
            else:
                logger.info(f"Processo {process_num} não demanda liquidação de frequência/ponto.")

            # 7. Atualização de Estado Transacional no Banco
            self.repo.update_status(process_num, "CONCLUIDO")
            logger.info(f"[JOB SUCCESS] Processo {process_num} finalizado e persistido em /{s3_base_prefix}.")

        except Exception as e:
            logger.error(f"[JOB FAILED] Falha no processamento de {process_num}: {e}", exc_info=True)
            self.repo.update_status(process_num, "ERRO_LLM")

        finally:
            # Higienização obrigatória de disco local temporário (Zero resíduo entre jobs)
            local_pdf_path.unlink(missing_ok=True)
            if process_work_dir.exists():
                shutil.rmtree(process_work_dir, ignore_errors=True)

    def _execute_typist_flow(
        self, 
        segments: List[Dict[str, Any]], 
        process_num: str, 
        work_dir: Path, 
        s3_prefix: str
    ) -> None:
        """
        Executa a extração contábil com Bypass de BERT:
        Lê texto puro de espelhos/cartões de ponto via fitz e submete ao TypistAgent.
        """
        logger.info(f"Bypass de BERT: Mapeando anexos de frequência para {process_num}...")

        # Filtra exclusivamente arquivos tabulares de frequência mapeados pelo TOC
        tabular_pieces = [
            s for s in segments 
            if s.get("category") in (DocumentCategory.TABULAR.value, "tabular_ponto")
        ]

        if not tabular_pieces:
            logger.warning(f"Typist acionado, mas nenhuma peça tabular identificada no TOC de {process_num}.")
            return

        tabular_texts: List[str] = []
        pages_read = 0

        for piece in tabular_pieces:
            if pages_read >= self.max_tabular_pages:
                break

            doc = fitz.open(piece["path"])
            for page in doc:
                if pages_read >= self.max_tabular_pages:
                    break

                text = page.get_text("text").strip()
                if text:
                    tabular_texts.append(
                        f"--- [DOC: {piece['title']} | ID: {piece['pje_id']} | "
                        f"Fls. {piece['fls_inicio'] + page.number}] ---\n{text}"
                    )
                    pages_read += 1
            doc.close()

        if not tabular_texts:
            logger.warning(f"Peças tabulares sem texto digital legível (possível imagem escaneada) em {process_num}.")
            return

        raw_context = "\n\n".join(tabular_texts)
        
        # O TypistAgent processa via Fast-Path Determinístico ou Micro-Lotes com Schema estrito
        planilhas = self.typist.process_tabular_data(
            text_context=raw_context, 
            process_num=process_num, 
            output_dir=work_dir,
            mode=self.execution_mode
        )

        for path in planilhas:
            self.storage.upload_file(f"{s3_prefix}/{path.name}", path)
            logger.info(f"Planilha contábil enviada ao MinIO: {s3_prefix}/{path.name}")