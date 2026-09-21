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
from pipeline.excel_builder import ExcelReportBuilder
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
        self.is_local_mode = self.execution_mode not in ("test", "openrouter")
        ollama_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
        if not self.is_local_mode:
            self.decisions_budget = 15_000
            self.rag_max_blocks = 6
        elif ollama_ctx >= 12288:
            self.decisions_budget = 13_000
            self.rag_max_blocks = 5
        else:
            self.decisions_budget = 8_000
            self.rag_max_blocks = 3

        logger.info(
            f"PipelineOrchestrator pronto | Modo: {self.execution_mode.upper()} | "
            f"Contexto decisório: {self.decisions_budget} chars | TMP: {self.tmp_dir.absolute()}"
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
            logger.info(f"Baixando {object_key} do MinIO...")
            self.storage.download_file(object_key, local_pdf_path)

            # 1. Segmentação física por sumário TOC
            segments: List[Dict[str, Any]] = self.segmenter.segment_by_toc(local_pdf_path, process_work_dir)
            if not segments:
                raise ValueError(f"Segmentação vazia para o processo {process_num}.")

            # 2. Fase Processual e Metadados Cadastrais
            todos_titulos = [s.get("title", "") for s in segments]
            fase_detectada = PreambleHarvester.detect_fase_processual(todos_titulos)

            # Apenas atos de mérito DO processo entram no contexto da LLM:
            # remove "Documento Diverso" com sentenças de outros processos,
            # despachos, pareceres e atos ordinatórios classificados como DECISORIO.
            decisoes_pecas = [
                s for s in segments
                if s.get("category") == DocumentCategory.DECISORIO.value
                and self._is_ato_merito(s.get("title", ""))
            ]

            descartadas = [
                s.get("title", "") for s in segments
                if s.get("category") == DocumentCategory.DECISORIO.value
                and not self._is_ato_merito(s.get("title", ""))
            ]
            if descartadas:
                logger.info(
                    f"Filtro de mérito: {len(descartadas)} peça(s) não-ruling removidas do "
                    f"contexto decisório: {descartadas}"
                )

            # Prioriza a Sentença de Mérito (extensa) sobre a Sentença de Embargos (curta)
            sentenca_principal_path = None
            for dec in decisoes_pecas:
                tit = dec.get("title", "").lower()
                if any(k in tit for k in ["sentenca", "sentença", "decisao", "decisão"]) and "embargos" not in tit:
                    sentenca_principal_path = dec["path"]
                    break
            if not sentenca_principal_path and decisoes_pecas:
                sentenca_principal_path = decisoes_pecas[0]["path"]

            pre_metadata = PreambleHarvester.harvest(
                doc_path=str(local_pdf_path), 
                process_num=process_num, 
                sentenca_path=sentenca_principal_path
            )
            pre_metadata["fase_processual"] = fase_detectada

            # 3. Extração das Decisões e Catálogo
            # No catálogo, peças decisórias também passam pelo filtro de mérito,
            # evitando que a reconciliação vincule a 'Sentença' a um ID errado
            # (ex: 'Documento Diverso (3- SENTENÇA CONDENOU...)' de outro processo).
            catalogo_pecas = []
            for s in segments:
                cat = s.get("category", "")
                if cat == DocumentCategory.DECISORIO.value and not self._is_ato_merito(s.get("title", "")):
                    continue
                if cat in (DocumentCategory.DECISORIO.value, DocumentCategory.CONTRATUAL.value, DocumentCategory.TABULAR.value, "tabular_ponto"):
                    catalogo_pecas.append({
                        "titulo": s.get("title", ""),
                        "pje_id": s.get("pje_id", "N/A"),
                        "fls": f"Fls. {s.get('fls_inicio', 1)} a {s.get('fls_fim', 1)}",
                        "tipo": cat
                    })

            blocos_decisoes = self._build_decisoes_blocos(decisoes_pecas)

            # 4. RAG de apoio — indexa SOMENTE os atos de mérito reais, impedindo
            # que dispositivos de processos alheios (ex: ACP anexada) contaminem
            # o contexto temático (busca por 'CONDENO A RECLAMADA', 'JULGO' etc.)
            self.rag.build_index(decisoes_pecas)
            contexto_rag = self.rag.extract_thematic_context(max_blocks=self.rag_max_blocks)

            context_final = (
                f"=== ACERVO DECISÓRIO COMPLETO ===\n\n"
                f"{''.join(blocos_decisoes)}\n\n"
                f"=== ELEMENTOS COMPLEMENTARES DOS AUTOS ===\n\n"
                f"{contexto_rag}"
            )

            # 5. Agente Analista: Gera dados das Abas A e B
            logger.info(f"Acionando AnalystAgent ({self.execution_mode})...")
            analysis_data = self.analyst.analyze(
                context=context_final, 
                process_num=process_num, 
                mode=self.execution_mode,
                pre_meta=pre_metadata,
                catalogo_pecas=catalogo_pecas
            )

            # 6. Geração do Resumo Inicial (XLSX Abas A e B ou Parecer de Improcedência)
            report_path = self.analyst.generate_report(analysis_data, process_num, process_work_dir)
            self.storage.upload_file(f"{s3_base_prefix}/{report_path.name}", report_path)
            logger.info(f"Resumo inicial persistido no MinIO: {s3_base_prefix}/{report_path.name}")

            verbas_ativas = analysis_data.get("verbas_deferidas", [])
            totalmente_improcedente = (
                analysis_data.get("resultado_acao", "").strip().lower() == "totalmente improcedente"
            )

            if totalmente_improcedente and len(verbas_ativas) == 0:
                logger.info(f"[JOB SUCCESS] Processo {process_num} sem verbas líquidas (Ação Totalmente Improcedente).")
                self.repo.update_status(process_num, "CONCLUIDO")
                return

            if analysis_data.get("requer_cartao_ponto") or analysis_data.get("requer_digitacao"):
                logger.info(f"Processo {process_num} requer cartão de ponto. Acionando Typist...")
                self._execute_typist_flow(segments, process_num, process_work_dir, s3_base_prefix)

            if analysis_data.get("requer_ficha_financeira"):
                logger.info(f"Processo {process_num} requer ficha financeira. Extraindo rubricas...")
                self._execute_ficha_financeira_flow(segments, process_num, report_path, s3_base_prefix)

            self.repo.update_status(process_num, "CONCLUIDO")
            logger.info(f"[JOB SUCCESS] Processo {process_num} finalizado com sucesso.")

        except Exception as e:
            logger.error(f"[JOB FAILED] Falha no processo {process_num}: {e}", exc_info=True)
            self.repo.update_status(process_num, "ERRO_LLM")
        finally:
            local_pdf_path.unlink(missing_ok=True)
            if process_work_dir.exists():
                shutil.rmtree(process_work_dir, ignore_errors=True)

    # Títulos que INDICAM ato de mérito real (ruling do próprio processo)
    MERITO_INCLUDE = ("sentenca", "sentença", "acordao", "acórdão", "embargos de declaracao", "embargos de declaração", "decisao", "decisão")
    # Títulos que PROVAM que a peça não é o ruling do processo (anexos de outros
    # processos, atos ordinatórios e peças auxiliares), ainda que mencionem
    # "sentença"/"acórdão" no nome (ex: "Documento Diverso (3- SENTENÇA ...)").
    MERITO_EXCLUDE = (
        "documento diverso", "parecer", "despacho", "certidao", "certidão",
        "termo de audiencia", "termo de audiência", "mandado", "oficio", "ofício",
        "intimacao", "intimação", "alvara", "alvará", "dispositivo", "edital"
    )

    @classmethod
    def _is_ato_merito(cls, titulo: str) -> bool:
        """
        Filtra o que realmente é decisão de mérito DO processo, removendo
        'Documento Diverso' com sentenças/acórdãos de outras ações, despachos,
        pareceres e atos ordinatórios classificados como DECISORIO por léxico.
        """
        t = (titulo or "").lower()
        if any(ex in t for ex in cls.MERITO_EXCLUDE):
            return False
        return any(inc in t for inc in cls.MERITO_INCLUDE)

    @staticmethod
    def _slice_decision_text(texto: str, head_chars: int, tail_chars: int) -> str:
        """
        Estratégia cabeça+cauda: o RELATÓRIO DOS FATOS (admissão, demissão, função,
        salário) está no INÍCIO da sentença, e o DISPOSITIVO (a condenação, após
        'ANTE O EXPOSTO' / 'JULGO') está no FIM. O corte ingênuo [:N] eliminava o
        dispositivo, fazendo a LLM concluir improcedência indevidamente.
        """
        texto = texto.strip()
        if len(texto) <= head_chars + tail_chars:
            return texto
        return (
            f"{texto[:head_chars]}\n\n"
            f"[...trecho intermediário da fundamentação omitido para caber no contexto...]\n\n"
            f"{texto[-tail_chars:]}"
        )

    def _build_decisoes_blocos(self, decisoes_pecas: List[Dict[str, Any]]) -> List[str]:
        """
        Concatena todas as peças decisórias (Sentença de Mérito, Embargos, Acórdãos)
        com tags XML, fatiando cada uma em cabeça+cauda e respeitando um orçamento
        global de caracteres compatível com a janela de contexto do modelo local.
        """
        # Budget global do bloco decisório, escalonado pela janela real do provedor
        MAX_TOTAL_CHARS = self.decisions_budget
        if self.decisions_budget >= 12_000:
            HEAD_FIRST, TAIL_FIRST = 7000, 3500   # janela ampla (nuvem ou num_ctx >= 12k)
            HEAD_NEXT, TAIL_NEXT = 3000, 2000
        else:
            # Janela local apertada (8192): prioriza cabeça+cauda da sentença de mérito
            HEAD_FIRST, TAIL_FIRST = 4800, 2400
            HEAD_NEXT, TAIL_NEXT = 2000, 1200

        blocos: List[str] = []
        total_chars = 0

        for idx, dec in enumerate(decisoes_pecas):
            titulo = dec.get("title", "Decisão").upper()
            pje_id = dec.get("pje_id", "N/A")
            data_doc = dec.get("data", "N/A")

            texto_peca = ""
            try:
                d = fitz.open(dec["path"])
                for page in d:
                    t = page.get_text("text").strip()
                    if t:
                        texto_peca += t + "\n"
                d.close()
            except Exception as e:
                logger.error(f"Erro ao ler decisão {dec.get('title')}: {e}")

            texto_peca = texto_peca.strip()
            if not texto_peca:
                continue

            head, tail = (HEAD_FIRST, TAIL_FIRST) if idx == 0 else (HEAD_NEXT, TAIL_NEXT)

            restante = MAX_TOTAL_CHARS - total_chars
            if restante <= 500:
                logger.warning(f"Orçamento de contexto decisório esgotado; peça '{titulo}' omitida do prompt.")
                break

            cap = min(head + tail, restante)
            prop_head = max(int(cap * head / (head + tail)), 200)
            head, tail = prop_head, cap - prop_head

            trecho = self._slice_decision_text(texto_peca, head, tail)
            total_chars += len(trecho)

            blocos.append(
                f"<ato_decisorio titulo='{titulo}' id='{pje_id}' data='{data_doc}'>\n"
                f"{trecho}\n"
                f"</ato_decisorio>"
            )

        if not blocos:
            logger.warning("Nenhum texto decisório extraído para compor o contexto da LLM.")
            blocos.append("<ato_decisorio>Decisões não legíveis ou ausentes dos autos.</ato_decisorio>")

        return blocos

    def _execute_ficha_financeira_flow(
        self, 
        segments: List[Dict[str, Any]], 
        process_num: str, 
        xlsx_path: Path, 
        s3_prefix: str
    ) -> None:
        """Localiza as fichas financeiras nos autos e injeta a Aba C no arquivo XLSX."""
        ficha_keywords = ["ficha financeira", "fichas financeiras", "holerite", "recibo de pagamento", "contracheque", "extrato"]
        
        pecas_financeiras = [
            s for s in segments 
            if any(k in s.get("title", "").lower() for k in ficha_keywords)
        ]

        if not pecas_financeiras:
            logger.warning(f"Ficha financeira requerida, mas nenhuma peça localizada no TOC de {process_num}.")
            return

        textos = []
        for p in pecas_financeiras[:20]:
            try:
                d = fitz.open(p["path"])
                for page in d:
                    t = page.get_text("text").strip()
                    if t:
                        textos.append(t)
                d.close()
            except Exception as e:
                logger.error(f"Erro ao ler peça financeira {p.get('title')}: {e}")

        raw_context = "\n\n".join(textos)
        ficha_resultado = self.typist.process_ficha_financeira(raw_context, process_num, mode=self.execution_mode)

        if ficha_resultado.get("colunas_verbas") and ficha_resultado.get("linhas"):
            # Anexa Aba C ao arquivo existente e sobrescreve
            ExcelReportBuilder.append_ficha_financeira(xlsx_path, ficha_resultado)
            
            # Reenvia o XLSX atualizado para o MinIO
            self.storage.upload_file(f"{s3_prefix}/{xlsx_path.name}", xlsx_path)
            logger.info(f"Aba 'Ficha Financeira' consolidada e regravada no MinIO: {s3_prefix}/{xlsx_path.name}")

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