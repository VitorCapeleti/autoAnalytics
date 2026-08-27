import os
import time
import logging
import shutil
from pathlib import Path
from worker.database.repository import ProcessRepository
from worker.storage.minio_manager import MinioManager
from worker.pipeline.pdf_segmenter import PdfSegmenter

logger = logging.getLogger(__name__)

class PipelineOrchestrator:
    def __init__(self):
        self.repo = ProcessRepository()
        self.storage = MinioManager()
        self.segmenter = PdfSegmenter()
        env_tmp_dir = os.getenv("LEXCALC_TMP_DIR", "./.tmp_lexcalc")
        self.tmp_dir = Path(env_tmp_dir)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Volume temporário inicializado em: {self.tmp_dir.absolute()}")

    def run_worker_loop(self):
        logger.info("Worker loop de extração de PDF iniciado...")
        while True:
            try:
                record = self.repo.consume_next_pending()
                if not record:
                    time.sleep(5)
                    continue

                process_num, object_key = record
                logger.info(f"[JOB START] Extraindo PDF do processo {process_num}")
                self._process_document(process_num, object_key)
                
            except Exception as e:
                logger.error(f"Erro transacional no loop de consumo: {e}")
                time.sleep(5)

    def _process_document(self, process_num: str, object_key: str):
        local_pdf_path = self.tmp_dir / f"{process_num}.pdf"
        output_dir = self.tmp_dir / process_num
        
        try:
            output_dir.mkdir(exist_ok=True)

            logger.info(f"Download via S3: {object_key} -> {local_pdf_path}")
            self.storage.download_file(object_key, local_pdf_path)
            
            segments = self.segmenter.segment_by_toc(local_pdf_path, output_dir)
            logger.info(f"Processo {process_num}: {len(segments)} peças extraídas e salvas em {output_dir}.")

            # TODO: Integração da Fase 2
            # 1. Acionar embeddings (RAG) nos segmentos alvo.
            # 2. Submeter inferência para Agente Analista (Groq/Claude).
            # 3. Executar Agente Digitador nos cartões de ponto/fichas.
            # 4. Fazer upload dos binários/relatórios resultantes para MinIO.

            self.repo.update_status(process_num, "AGUARDANDO_LLM")

        except Exception as e:
            logger.error(f"Falha de processamento no processo {process_num}: {e}")
            self.repo.update_status(process_num, "ERRO_EXTRACAO")
            
        finally:
            # Varredura (Cleanup) obrigatória mitigando Out-Of-Memory e saturação de disco
            logger.info(f"Cleanup de artefatos temporários: {process_num}")
            
            # Remove arquivo monolítico (~100-200MB)
            local_pdf_path.unlink(missing_ok=True)
            
            # Remove diretório fracionado e seus componentes recursivamente
            if output_dir.exists():
                shutil.rmtree(output_dir, ignore_errors=True)