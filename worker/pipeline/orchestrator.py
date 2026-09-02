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

        logger.info(f"Pipeline inicializado [Modo: {self.execution_mode.upper()} | TMP: {self.tmp_dir.absolute()}]")

    def run_worker_loop(self, stop_event: Optional[Any] = None) -> None:
        """Loop de consumo atômico via SELECT ... FOR UPDATE SKIP LOCKED."""
        logger.info("Worker loop de extração e liquidação processual iniciado.")
        
        while stop_event is None or not stop_event.is_set():
            try:
                record = self.repo.consume_next_pending()
                if not record:
                    time.sleep(3)
                    continue

                process_num, object_key = record
                logger.info(f"[JOB START] Iniciando pipeline do processo {process_num}")
                self._process_document(process_num, object_key)

            except Exception as e:
                logger.error(f"Exceção no ciclo transacional do worker: {e}", exc_info=True)
                time.sleep(3)

    def _process_document(self, process_num: str, object_key: str) -> None:
        local_pdf_path = self.tmp_dir / f"{process_num}.pdf"
        process_work_dir = self.tmp_dir / process_num
        s3_base_prefix = f"processo_{process_num}"

        try:
            process_work_dir.mkdir(parents=True, exist_ok=True)

            # 1. Download do PDF master dos autos
            self.storage.download_file(object_key, local_pdf_path)

            # 2. Segmentação por TOC / Fallback Geométrico com metadados PJe
            segments: List[Dict[str, Any]] = self.segmenter.segment_by_toc(local_pdf_path, process_work_dir)
            if not segments:
                raise ValueError(f"Segmentação vazia. Não foi possível extrair peças do processo {process_num}.")

            # 3. Indexação RAG Híbrido
            self.rag.build_index(segments)

            # 4. Mineração Estruturada + Preâmbulo Cadastral Garantido
            doc_master = fitz.open(str(local_pdf_path))
            preambulo = self.segmenter.extract_preamble_metadata(doc_master)
            doc_master.close()

            context_rag = self.rag.extract_thematic_context()
            
            # Garante que identificação das partes e distribuição estejam no topo do prompt
            context = f"{preambulo}\n\n=== EIXOS DECISÓRIOS E PROBATÓRIOS ===\n\n{context_rag}"
            if not context.strip():
                logger.warning(f"Contexto RAG vazio para {process_num}. Tentando fallback direto.")
                context = f"Não foi possível extrair texto relevante via RAG para o processo {process_num}."

            # 5. Agente Analista: Inferência e Geração da Ficha de Parametrização (.docx)
            logger.info(f"Acionando AnalystAgent ({self.execution_mode})...")
            analysis_data = self.analyst.analyze(
                context=context, 
                process_num=process_num, 
                mode=self.execution_mode
            )

            report_path = self.analyst.generate_report(analysis_data, process_num, process_work_dir)
            self.storage.upload_file(f"{s3_base_prefix}/{report_path.name}", report_path)
            logger.info(f"Relatório persistido no S3: {s3_base_prefix}/{report_path.name}")

            # 6. Agente Digitador: Bypass de BERT para Dados Tabulares
            if analysis_data.get("requer_digitacao"):
                self._execute_typist_flow(segments, process_num, process_work_dir, s3_base_prefix)

            # 7. Conclusão do Job
            self.repo.update_status(process_num, "CONCLUIDO")
            logger.info(f"[JOB SUCCESS] Processo {process_num} concluído com sucesso.")

        except Exception as e:
            logger.error(f"[JOB FAILED] Falha crítica no processamento de {process_num}: {e}", exc_info=True)
            self.repo.update_status(process_num, "ERRO_LLM")

        finally:
            # Higienização de disco físico volátil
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
        """Extrai texto bruto de cartões de ponto/fichas sem consumir BERT nem gerar embeddings."""
        logger.info(f"Executando TypistAgent (Bypass de BERT) para {process_num}...")
        
        tabular_pieces = [
            s for s in segments 
            if s.get("category") == DocumentCategory.TABULAR.value
        ]

        if not tabular_pieces:
            logger.warning(f"Requer digitação indicado, porém nenhuma peça tabular identificada no TOC de {process_num}.")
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
                        f"--- [DOC: {piece['title']} | ID: {piece['pje_id']} | Fls. {piece['fls_inicio'] + page.number}] ---\n"
                        f"{text}"
                    )
                    pages_read += 1
            doc.close()

        if not tabular_texts:
            logger.warning(f"Peças tabulares sem texto extraível em {process_num}.")
            return

        raw_context = "\n\n".join(tabular_texts)
        planilhas = self.typist.process_tabular_data(
            text_context=raw_context, 
            process_num=process_num, 
            output_dir=work_dir,
            mode=self.execution_mode
        )

        for path in planilhas:
            self.storage.upload_file(f"{s3_prefix}/{path.name}", path)
            logger.info(f"Artefato contábil persistido no S3: {s3_prefix}/{path.name}")