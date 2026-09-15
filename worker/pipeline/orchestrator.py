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
        self.max_tabular_pages = int(os.getenv("MAX_TABULAR_PAGES", "250"))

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
        local_pdf_path = self.tmp_dir / f"{process_num}.pdf"
        process_work_dir = self.tmp_dir / process_num
        s3_base_prefix = f"processo_{process_num}"

        try:
            process_work_dir.mkdir(parents=True, exist_ok=True)

            # 1. Download do PDF master dos autos do MinIO
            logger.info(f"Baixando {object_key} do MinIO...")
            self.storage.download_file(object_key, local_pdf_path)

            # 2. Segmentação física por sumário TOC / Fallback Geométrico
            segments: List[Dict[str, Any]] = self.segmenter.segment_by_toc(local_pdf_path, process_work_dir)
            if not segments:
                raise ValueError(f"Segmentação vazia: nenhuma peça identificada no processo {process_num}.")

            # 3. Deteção Dinâmica da Fase Processual via análise do sumário
            todos_titulos = [s.get("title", "") for s in segments]
            fase_detectada = PreambleHarvester.detect_fase_processual(todos_titulos)
            logger.info(f"Fase processual identificada para {process_num}: {fase_detectada}")

            # 4. Mapeamento de todas as peças decisórias (Mérito, Embargos e Recursos)
            decisoes_pecas = [
                s for s in segments 
                if s.get("category") == DocumentCategory.DECISORIO.value
            ]
            catalogo_pecas = []
            for s in segments:
                cat = s.get("category", "")
                if cat in (DocumentCategory.DECISORIO.value, DocumentCategory.CONTRATUAL.value, "tabular_ponto"):
                    catalogo_pecas.append({
                        "titulo": s.get("title", ""),
                        "pje_id": s.get("pje_id", "N/A"),
                        "fls": f"Fls. {s.get('fls_inicio', 1)} a {s.get('fls_fim', 1)}",
                        "tipo": cat
                    })

            # Identifica a Sentença principal para extração de preâmbulo e relatório contratual
            sentenca_principal_path: Optional[str] = None
            for dec in decisoes_pecas:
                tit = dec.get("title", "").lower()
                if any(k in tit for k in ["sentenca", "sentença", "decisao", "decisão"]) and "embargos" not in tit:
                    sentenca_principal_path = dec["path"]
                    break
            
            # Se não achou com o filtro estrito, pega a primeira peça decisória disponível
            if not sentenca_principal_path and decisoes_pecas:
                sentenca_principal_path = decisoes_pecas[0]["path"]

            # 5. Extração Determinística de Metadados (Capa do PJe + Relatório da Sentença)
            pre_metadata = PreambleHarvester.harvest(
                doc_path=str(local_pdf_path), 
                process_num=process_num, 
                sentenca_path=sentenca_principal_path
            )
            # Injeta a fase processual calculada a partir do sumário
            pre_metadata["fase_processual"] = fase_detectada

            # 6. Coleta Integral e Encadeada das Decisões Judiciais (Sentença + Embargos)
            blocos_decisoes = []
            for dec in decisoes_pecas:
                doc_path = dec["path"]
                titulo = dec.get("title", "Decisão").upper()
                pje_id = dec.get("pje_id", "N/A")
                data_doc = dec.get("data", "N/A")

                texto_peca = ""
                try:
                    d = fitz.open(doc_path)
                    for page in d:
                        t = page.get_text("text").strip()
                        if t:
                            texto_peca += t + "\n"
                    d.close()
                except Exception as e:
                    logger.error(f"Erro ao extrair texto da decisão {titulo} ({doc_path}): {e}")

                if texto_peca.strip():
                    # Mantém até 12.000 caracteres por decisão para não estourar a janela do Qwen
                    bloco = (
                        f"<ato_decisorio titulo='{titulo}' id='{pje_id}' data='{data_doc}'>\n"
                        f"{texto_peca.strip()[:16000]}\n"
                        f"</ato_decisorio>"
                    )
                    blocos_decisoes.append(bloco)

            contexto_decisoes = "\n\n".join(blocos_decisoes)
            if not contexto_decisoes.strip():
                logger.warning(f"Nenhum texto extraído das peças decisórias de {process_num}.")
                contexto_decisoes = "Decisões não legíveis ou ausentes dos autos."

            # 7. Indexação RAG Híbrido de Suporte (Peças Contratuais, CTPS, Ficha de Registro)
            logger.info("Indexando acervo probatório no RAG Híbrido para dados contratuais...")
            self.rag.build_index(segments)
            contexto_rag = self.rag.extract_thematic_context()

            # 8. Montagem do Contexto Final Estruturado
            context_final = (
                f"=== ACERVO DECISÓRIO COMPLETO (SENTENÇA E EMBARGOS) ===\n\n"
                f"{contexto_decisoes}\n\n"
                f"=== ELEMENTOS COMPLEMENTARES DOS AUTOS (RAG HÍBRIDO) ===\n\n"
                f"{contexto_rag}"
            )

            # 9. Agente Analista: Inferência e Geração da Ficha (.docx)
            logger.info(f"Acionando AnalystAgent ({self.execution_mode})...")
            analysis_data = self.analyst.analyze(
                context=context_final, 
                process_num=process_num, 
                mode=self.execution_mode,
                pre_meta=pre_metadata,
                catalogo_pecas=catalogo_pecas
            )

            report_path = self.analyst.generate_report(analysis_data, process_num, process_work_dir)
            self.storage.upload_file(f"{s3_base_prefix}/{report_path.name}", report_path)
            logger.info(f"Relatório persistido com sucesso: {s3_base_prefix}/{report_path.name}")

            # 10. Agente Digitador: Bypass de BERT para Dados Tabulares de Frequência
            if analysis_data.get("requer_digitacao"):
                logger.info(f"Processo {process_num} requer apuração contábil. Acionando TypistAgent...")
                self._execute_typist_flow(segments, process_num, process_work_dir, s3_base_prefix)
            else:
                logger.info(f"Processo {process_num} não demanda apuração de frequência/ponto.")

            # 11. Conclusão do Job no Banco de Dados
            self.repo.update_status(process_num, "CONCLUIDO")
            logger.info(f"[JOB SUCCESS] Processo {process_num} finalizado e persistido em /{s3_base_prefix}.")

        except Exception as e:
            logger.error(f"[JOB FAILED] Falha crítica no processamento de {process_num}: {e}", exc_info=True)
            self.repo.update_status(process_num, "ERRO_LLM")

        finally:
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
        Executa a extração contábil com Bypass de BERT cobrindo todo o histórico do cartão,
        sem truncamento de anos/períodos.
        """
        logger.info(f"Bypass de BERT: Mapeando anexos de frequência para {process_num}...")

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
                logger.warning(f"Teto de páginas tabulares atingido ({self.max_tabular_pages} páginas lidas).")
                break

            doc = fitz.open(piece["path"])
            total_doc_pages = len(doc)
            logger.info(f"Lendo peça '{piece['title']}' ({total_doc_pages} páginas)...")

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
            logger.warning(f"Peças tabulares sem texto digital legível em {process_num}.")
            return

        logger.info(f"Typist: Total de {pages_read} página(s) tabulares carregadas para processamento.")
        raw_context = "\n\n".join(tabular_texts)
        
        planilhas = self.typist.process_tabular_data(
            text_context=raw_context, 
            process_num=process_num, 
            output_dir=work_dir,
            mode=self.execution_mode
        )

        for path in planilhas:
            self.storage.upload_file(f"{s3_prefix}/{path.name}", path)
            logger.info(f"Planilha contábil enviada ao MinIO: {s3_prefix}/{path.name}")