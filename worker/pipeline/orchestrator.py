import os
import time
import logging
from pathlib import Path
from database.repository import ProcessRepository
from storage.minio_manager import MinioManager
from pipeline.pdf_segmenter import PdfSegmenter
from pipeline.rag_engine import HybridRAG
from agents.analyst import AnalystAgent
from agents.typist import TypistAgent

logger = logging.getLogger(__name__)

class PipelineOrchestrator:
    def __init__(self):
        self.repo = ProcessRepository()
        self.storage = MinioManager()
        self.segmenter = PdfSegmenter()
        env_tmp_dir = os.getenv("LEXCALC_TMP_DIR", "./.tmp_lexcalc")
        self.tmp_dir = Path(env_tmp_dir)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.rag = HybridRAG()
        self.analyst = AnalystAgent()
        self.typist = TypistAgent()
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
        s3_base_prefix = f"processo_{process_num}"
        
        try:
            output_dir.mkdir(exist_ok=True)
            self.storage.download_file(object_key, local_pdf_path)
            
            # 1. Segmentação
            segments = self.segmenter.segment_by_toc(local_pdf_path, output_dir)
            segment_paths = [Path(s["path"]) for s in segments]
            
            # 2. Indexação RAG
            self.rag.build_index(segment_paths)
            
            # 3. Consultas Específicas (Contexto Cirúrgico para o Analista)
            logger.info(f"Minerando contexto alvo no RAG para o processo {process_num}...")
            
            q_dispositivo = self.rag.search("sentença dispositivo julgamento procedência improcedência mérito", top_k=4)
            q_verbas = self.rag.search("verbas deferidas condenação pagamento horas extras adicional periculosidade", top_k=3)
            q_datas = self.rag.search("contrato de trabalho admissão demissão ajuizamento rescisão", top_k=2)
            
            # Desduplicação de chunks recuperados
            unique_chunks = {chunk["text"] for chunk in (q_dispositivo + q_verbas + q_datas)}
            context = "\n\n---\n\n".join(unique_chunks)
            
            logger.info(f"Contexto montado: {len(unique_chunks)} blocos únicos (~{len(context)//4} tokens).")
            
            # 4. Inferência: Agente Analista
            logger.info(f"Submetendo processo {process_num} ao Analista LLM (Groq)...")
            analysis_data = self.analyst.analyze(context, process_num)
            
            report_path = self.analyst.generate_report(analysis_data, process_num, output_dir)
            self.storage.upload_file(f"{s3_base_prefix}/{report_path.name}", report_path)
            
            # 5. Acionamento Condicional: Agente Digitador
            if analysis_data.get("requer_digitacao"):
                logger.info(f"Processo {process_num} requer digitação. Acionando Typist...")
                raw_data_segments = [p for p in segment_paths if any(k in p.name.lower() for k in ["cartão", "ficha", "holerite"])]
                
                if raw_data_segments:
                    # Isola o RAG apenas para as peças financeiras para a extração tabular
                    self.rag.build_index(raw_data_segments)
                    q_financeiro = self.rag.search("cartão de ponto entrada saída ficha financeira salário rubricas", top_k=6)
                    raw_context = "\n\n".join([c["text"] for c in q_financeiro])
                    
                    planilhas = self.typist.process_tabular_data(raw_context, process_num, output_dir)
                    for plan_path in planilhas:
                        self.storage.upload_file(f"{s3_base_prefix}/{plan_path.name}", plan_path)
                else:
                    logger.warning(f"Digitação requerida, mas peças alvo não encontradas no PDF {process_num}.")

            self.repo.update_status(process_num, "CONCLUIDO")
            logger.info(f"Processo {process_num} finalizado e centralizado em /{s3_base_prefix}.")

        except Exception as e:
            logger.error(f"Falha de processamento no processo {process_num}: {e}")
            self.repo.update_status(process_num, "ERRO_LLM")
            
        finally:
            local_pdf_path.unlink(missing_ok=True)
            if output_dir.exists():
                import shutil
                shutil.rmtree(output_dir, ignore_errors=True)