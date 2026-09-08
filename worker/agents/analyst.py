import os
import re
import json
import logging
import requests
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import ollama
from pydantic import ValidationError
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from schema.schema_params import FichaParametrizacaoSchema

logger = logging.getLogger(__name__)


class AnalystAgent:
    def __init__(self):
        # Local (Ollama - Produção)
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3-lexcalc")
        self.ollama_client = ollama.Client(host=self.ollama_host)

        # Remoto (OpenRouter - Teste/Homologação)
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", os.getenv("AI_API_KEY", ""))
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", os.getenv("AI_MODEL_NAME", "meta-llama/llama-3.3-70b-instruct:free"))
        self.openrouter_url = "https://openrouter.ai/api/v1/chat/completions"

    @property
    def _system_prompt(self) -> str:
        return (
            "Você é um Analista Perito Calculista Judicial Trabalhista de alta precisão.\n"
            "Analise os autos contidos nas tags <documento> e preencha o schema JSON.\n\n"
            "DIRETRIZES TÉCNICAS E PERFORMANCE:\n"
            "1. RESPOSTAS TELEGRÁFICAS: Preencha cada campo de forma estritamente técnica, objetiva e curta. Não escreva explicações, justificativas ou preâmbulos.\n"
            "2. REGRA DE PROCEDÊNCIA: Preencha a lista 'verbas_deferidas' EXCLUSIVAMENTE com títulos acolhidos no DISPOSITIVO judicial. Ignore pedidos julgados improcedentes ou meras alegações da inicial.\n"
            "3. RASTREABILIDADE: Utilize os atributos de 'peca', 'id' e 'fls' das tags para preencher 'decisoes_fundamentadoras' e 'documentos_utilizados'.\n"
            "4. DETERMINISMO: NUNCA use aspas duplas (\") no valor das strings; use aspas simples (')."
        )

    # =========================================================================
    # PARSERS, DESEMBRULHO E CORREÇÃO DE JSON
    # =========================================================================
    @staticmethod
    def _clean_and_parse_json(text: str) -> Dict[str, Any]:
        """Extrai blocos JSON, remove markdown e trata vírgulas órfãs."""
        text = text.strip()
        if "```" in text:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
            if match:
                text = match.group(1).strip()

        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1:
            text = text[start:end + 1]

        # Tratamento de vírgulas trailing antes de fechar chaves/colchetes
        text = re.sub(r',\s*([\]}])', r'\1', text)

        return json.loads(text)

    @staticmethod
    def _unwrap_root_dict(data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normaliza respostas de modelos como Nemotron, MiniMax e Llama:
        1. Remove chave raiz envelopada (ex: {"ficha_calculo": {...}}).
        2. Mapeia chaves PascalCase/Classe para snake_case esperado pelo Pydantic.
        """
        if not isinstance(data, dict):
            return {}

        # Mapeamento de variações comuns emitidas por LLMs
        KEY_ALIASES = {
            "identificacaoprocesso": "identificacao",
            "identificacao_processo": "identificacao",
            "identificacao": "identificacao",
            
            "dadoscontratuais": "contrato",
            "dados_contratuais": "contrato",
            "contrato": "contrato",
            
            "decisaofundamentadora": "decisoes_fundamentadoras",
            "decisoesfundamentadoras": "decisoes_fundamentadoras",
            "decisoes_fundamentadoras": "decisoes_fundamentadoras",
            
            "verbaparametrizada": "verbas_deferidas",
            "verbasparametrizadas": "verbas_deferidas",
            "verbas_deferidas": "verbas_deferidas",
            
            "criteriosatualizacaoencargos": "atualizacao_encargos",
            "criterios_atualizacao_encargos": "atualizacao_encargos",
            "atualizacao_encargos": "atualizacao_encargos",
            
            "pontoatencao": "pontos_atencao",
            "pontosatencao": "pontos_atencao",
            "pontos_atencao": "pontos_atencao",
            
            "documentoutilizado": "documentos_utilizados",
            "documentosutilizados": "documentos_utilizados",
            "documentos_utilizados": "documentos_utilizados",
            
            "requer_digitacao": "requer_digitacao",
            "requerdigitacao": "requer_digitacao"
        }

        # Se houver apenas uma chave externa envelopando tudo, extrai o miolo
        if len(data) == 1:
            inner_val = next(iter(data.values()))
            if isinstance(inner_val, dict):
                data = inner_val

        # Normaliza as chaves do dicionário para snake_case canônico
        normalized = {}
        for k, v in data.items():
            clean_k = k.lower().replace("_", "").replace("-", "")
            target_key = KEY_ALIASES.get(clean_k, k)
            
            # Se for uma única verba/decisão que deveria ser lista, converte em lista
            if target_key in ("verbas_deferidas", "decisoes_fundamentadoras", "documentos_utilizados"):
                if isinstance(v, dict):
                    v = [v]
                elif not isinstance(v, list):
                    v = []
            normalized[target_key] = v

        return normalized

    def _self_heal_json(self, raw_bad_output: str, error_details: str) -> Dict[str, Any]:
        """Loop de correção rápida: reenvia apenas o JSON quebrado e o erro sem o contexto do PDF."""
        logger.warning("Acionando loop de auto-correção sintática de JSON...")

        heal_system = (
            "Você é um validador de sintaxe JSON estrito. Sua única tarefa é consertar um JSON malformado "
            "para que ele seja compatível com o Pydantic Schema esperado.\n"
            "Retorne APENAS o JSON puro corrigido, sem explicações."
        )

        heal_prompt = (
            f"O seguinte payload falhou na validação:\n"
            f"--- ERRO ENCONTRADO ---\n{error_details}\n\n"
            f"--- JSON QUEBRADO ---\n{raw_bad_output}\n\n"
            f"Corrija os campos e a sintaxe para satisfazer o schema. Retorne apenas o JSON corrigido:"
        )

        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.openrouter_model,
            "messages": [
                {"role": "system", "content": heal_system},
                {"role": "user", "content": heal_prompt}
            ],
            "temperature": 0.1,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"}
        }

        resp = requests.post(self.openrouter_url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        fixed_text = resp.json()["choices"][0]["message"]["content"]
        
        parsed = self._clean_and_parse_json(fixed_text)
        return self._unwrap_root_dict(parsed)

    def _build_context_with_preamble(self, context: str, process_num: str, pre_meta: Optional[Dict[str, str]]) -> str:
        """Padroniza a injeção de metadados cadastrais e relatório para qualquer LLM."""
        meta = pre_meta or {}
        bloco_cadastral = (
            f"<metadados_obrigatorios>\n"
            f"Numero: {meta.get('numero_processo', process_num)}\n"
            f"Reclamante: {meta.get('reclamante', 'N/A')}\n"
            f"Reclamada: {meta.get('reclamada', 'N/A')}\n"
            f"Vara/TRT: {meta.get('vara_trt', 'N/A')}\n"
            f"Data Ajuizamento: {meta.get('data_ajuizamento', 'N/A')}\n"
            f"</metadados_obrigatorios>\n\n"
            f"<relatorio_sentenca_fatos>\n"
            f"{meta.get('relatorio_contratual', '')}\n"
            f"</relatorio_sentenca_fatos>"
        )
        return (
            f"PROCESSO PJe: {process_num}\n\n"
            f"{bloco_cadastral}\n\n"
            f"=== DECISÕES E DISPOSITIVO (RAG) ===\n\n"
            f"{context}\n\n"
            f"Preencha estritamente a Ficha de Parametrização no schema solicitado."
        )
    def _apply_post_processing(self, data: Dict[str, Any], pre_meta: Optional[Dict[str, str]]) -> Dict[str, Any]:
        """
        Garante simetria total entre local e remoto:
        1. Mescla determinística de metadados cadastrais omitidos pela LLM.
        2. Aplicação da regra de negócio de acionamento do TypistAgent.
        """
        meta = pre_meta or {}
        id_data = data.setdefault("identificacao", {})

        # Pós-validação cadastral defensiva
        campos_cadastrais = ["numero_processo", "reclamante", "reclamada", "vara_trt", "data_ajuizamento"]
        for key in campos_cadastrais:
            val_atual = id_data.get(key)
            val_harvester = meta.get(key)
            if (val_atual in ("N/A", "", None) or not str(val_atual).strip()) and val_harvester not in ("N/A", "", None):
                id_data[key] = val_harvester

        # Regra de negócio de jornada/liquidação
        return self._enforce_business_rules(data)

    # =========================================================================
    # INFERÊNCIA REMOTA (OPENROUTER COM TOOL CALLING + FALLBACK)
    # =========================================================================
    def analyze_openrouter(
        self, 
        context: str, 
        process_num: str, 
        pre_meta: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        logger.info(f"Analyst: Inferência remota OpenRouter ({self.openrouter_model})...")
        if not self.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY ausente.")

        user_prompt = self._build_context_with_preamble(context, process_num, pre_meta)
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json"
        }

        # Reforça schema no prompt para modelos que não suportam grammar sampling nativo
        schema_json = json.dumps(FichaParametrizacaoSchema.model_json_schema(), ensure_ascii=False)
        system_instructions = (
            f"{self._system_prompt}\n\n"
            f"SCHEMA JSON OBRIGATÓRIO:\n{schema_json}"
        )

        payload = {
            "model": self.openrouter_model,
            "messages": [
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"}
        }

        raw_output = ""
        try:
            resp = requests.post(self.openrouter_url, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]["message"]
            raw_output = choice.get("content", "")

            dict_data = self._clean_and_parse_json(raw_output)
            dict_data = self._unwrap_root_dict(dict_data)
            validated = FichaParametrizacaoSchema.model_validate(dict_data)
            data = validated.model_dump()
            return self._apply_post_processing(data, pre_meta)

        except (json.JSONDecodeError, ValidationError) as err:
            logger.warning(f"Falha de validação remota: {err}. Acionando auto-correção...")
            try:
                fixed_dict = self._self_heal_json(raw_output, str(err))
                validated = FichaParametrizacaoSchema.model_validate(fixed_dict)
                data = validated.model_dump()
                return self._apply_post_processing(data, pre_meta)
            except Exception as heal_err:
                logger.error(f"Auto-correção remota falhou: {heal_err}", exc_info=True)
                return self._fallback_data(process_num, f"Erro remoto: {str(heal_err)}")

        except Exception as e:
            logger.error(f"Falha de conexão com OpenRouter: {e}", exc_info=True)
            return self._fallback_data(process_num, str(e))

    # =========================================================================
    # INFERÊNCIA LOCAL (OLLAMA NA RTX 3060)
    # =========================================================================
    def _enforce_business_rules(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Regra de Negócio Determinística: Elimina 100% das falhas de omissão de digitação
        sem depender de capacidades inferenciais da LLM.
        """
        ponto_keywords = {
            "hora extra", "horas extras", "sobrejornada", "suplementar",
            "adicional noturno", "intervalo intrajornada", "intervalo interjornada",
            "banco de horas", "jornada", "dsr", "repouso semanal", "cartao de ponto"
        }

        # Analisa se qualquer verba deferida exige confronto com cartões de ponto
        verbas = data.get("verbas_deferidas", [])
        necessita_ponto = False

        for vb in verbas:
            nome = str(vb.get("nome_verba", "")).lower()
            comando = str(vb.get("comando_decisao", "")).lower()
            if any(kw in nome or kw in comando for kw in ponto_keywords):
                necessita_ponto = True
                break

        # Força o acionamento do TypistAgent se houver procedência em matéria de frequência/jornada
        data["requer_digitacao"] = data.get("requer_digitacao") or necessita_ponto
        return data
    
    def analyze_local(
        self, 
        context: str, 
        process_num: str, 
        pre_meta: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        logger.info(f"Analyst: Inferência local Ollama ({self.ollama_model})...")
        user_prompt = self._build_context_with_preamble(context, process_num, pre_meta)

        try:
            response = self.ollama_client.chat(
                model=self.ollama_model,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                format=FichaParametrizacaoSchema.model_json_schema(),
                options={
                    "temperature": 0.1,
                    "top_p": 0.1,
                    "num_ctx": 8192,
                    "num_predict": 2048
                }
            )
            raw = response['message']['content']
            parsed = FichaParametrizacaoSchema.model_validate_json(raw)
            data = parsed.model_dump()
            return self._apply_post_processing(data, pre_meta)

        except Exception as e:
            logger.error(f"Erro na inferência local Ollama: {e}", exc_info=True)
            return self._fallback_data(process_num, str(e))

        except Exception as e:
            logger.error(f"Erro na inferência local Ollama: {e}", exc_info=True)
            return self._fallback_data(process_num, str(e))

    def analyze(self, context: str, process_num: str, mode: Optional[str] = None, pre_meta: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Entrypoint unificado com suporte obrigatório a pre_meta em ambos os modos."""
        exec_mode = mode or os.getenv("EXECUTION_MODE", "production").lower()
        if exec_mode in ("test", "openrouter"):
            return self.analyze_openrouter(context, process_num, pre_meta=pre_meta)
        return self.analyze_local(context, process_num, pre_meta=pre_meta)

    def _fallback_data(self, process_num: str, error_msg: str) -> Dict[str, Any]:
        fallback = FichaParametrizacaoSchema(
            identificacao={"numero_processo": process_num, "fase_processual": "ERRO_ANALISE"},
            contrato={"admissao": "N/A", "demissao": "N/A", "modalidade_rescisao": "N/A", "ultimo_salario": "N/A"},
            decisoes_fundamentadoras=[],
            verbas_deferidas=[],
            atualizacao_encargos={},
            pontos_atencao={"divergencias_inconsistencias": f"Falha na análise LLM: {error_msg}"},
            documentos_utilizados=[],
            requer_digitacao=False
        )
        return fallback.model_dump()

    # =========================================================================
    # GERAÇÃO DOCX
    # =========================================================================
    def generate_report(self, analysis_data: Dict[str, Any], process_num: str, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        doc = Document()

        for s in doc.sections:
            s.top_margin = Inches(0.8)
            s.bottom_margin = Inches(0.8)
            s.left_margin = Inches(0.8)
            s.right_margin = Inches(0.8)

        style_normal = doc.styles['Normal']
        style_normal.font.name = 'Calibri'
        style_normal.font.size = Pt(10)
        style_normal.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

        title_p = doc.add_paragraph()
        r_title = title_p.add_run("FICHA DE PARAMETRIZAÇÃO DE CÁLCULO TRABALHISTA")
        r_title.bold = True
        r_title.font.size = Pt(14)
        r_title.font.color.rgb = RGBColor(0, 51, 102)

        sub_p = doc.add_paragraph()
        r_sub = sub_p.add_run("MODELO-BASE • PROJETO DE AUTOMATIZAÇÃO DE CÁLCULOS")
        r_sub.font.size = Pt(9)
        r_sub.font.color.rgb = RGBColor(0x7F, 0x8C, 0x8D)

        self._add_divider(doc)

        # 1. Identificação
        doc.add_heading("1. IDENTIFICAÇÃO DO PROCESSO", level=2)
        id_data = analysis_data.get("identificacao", {})
        t_id = doc.add_table(rows=6, cols=2)
        t_id.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._populate_key_value_table(t_id, [
            ("Número do processo:", id_data.get("numero_processo", process_num)),
            ("Reclamante:", id_data.get("reclamante", "N/A")),
            ("Reclamada:", id_data.get("reclamada", "N/A")),
            ("Vara / TRT:", id_data.get("vara_trt", "N/A")),
            ("Data de ajuizamento:", id_data.get("data_ajuizamento", "N/A")),
            ("Fase processual:", id_data.get("fase_processual", "N/A"))
        ])

        # 2. Dados Contratuais
        doc.add_heading("2. DADOS CONTRATUAIS", level=2)
        ct_data = analysis_data.get("contrato", {})
        t_ct = doc.add_table(rows=5, cols=2)
        t_ct.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._populate_key_value_table(t_ct, [
            ("Data de admissão:", ct_data.get("admissao", "N/A")),
            ("Data de desligamento:", ct_data.get("demissao", "N/A")),
            ("Modalidade da rescisão:", ct_data.get("modalidade_rescisao", "N/A")),
            ("Último salário / remuneração:", ct_data.get("ultimo_salario", "N/A")),
            ("Outros dados contratuais relevantes:", ct_data.get("outros_dados_relevantes", ""))
        ])

        # 3. Decisões Fundamentadoras
        doc.add_heading("3. DECISÕES QUE FUNDAMENTAM O CÁLCULO", level=2)
        decisoes = analysis_data.get("decisoes_fundamentadoras", [])
        t_dec = doc.add_table(rows=1 + max(len(decisoes), 1), cols=4)
        t_dec.alignment = WD_TABLE_ALIGNMENT.CENTER
        for idx, h in enumerate(["Ato processual", "ID / referência", "Data", "Efeito relevante para o cálculo"]):
            cell = t_dec.cell(0, idx)
            cell.text = h
            self._set_cell_header(cell)

        if decisoes:
            for r_idx, dec in enumerate(decisoes, start=1):
                t_dec.cell(r_idx, 0).text = str(dec.get("ato_processual", ""))
                t_dec.cell(r_idx, 1).text = str(dec.get("id_referencia", ""))
                t_dec.cell(r_idx, 2).text = str(dec.get("data", ""))
                t_dec.cell(r_idx, 3).text = str(dec.get("efeito_relevante", ""))
        else:
            t_dec.cell(1, 0).text = "Nenhuma decisão mapeada"
        self._style_table_borders(t_dec)

        # 4. Verbas Deferidas
        doc.add_heading("4. VERBAS DEFERIDAS E PARÂMETROS DE CÁLCULO", level=2)
        verbas = analysis_data.get("verbas_deferidas", [])
        if not verbas:
            doc.add_paragraph("Nenhuma verba deferida ou processo julgado improcedente.")
        else:
            for i, vb in enumerate(verbas, start=1):
                p_vbt = doc.add_paragraph()
                r_vbt = p_vbt.add_run(f"VERBA {i} — {str(vb.get('nome_verba', '')).upper()}")
                r_vbt.bold = True
                r_vbt.font.size = Pt(11)
                r_vbt.font.color.rgb = RGBColor(0, 51, 102)

                t_vb = doc.add_table(rows=8, cols=2)
                t_vb.alignment = WD_TABLE_ALIGNMENT.CENTER
                self._populate_key_value_table(t_vb, [
                    ("Critério / comando da decisão:", vb.get("comando_decisao", "")),
                    ("Período de apuração:", vb.get("periodo_apuracao", "")),
                    ("Base de cálculo:", vb.get("base_calculo", "")),
                    ("Percentual / quantidade / valor:", vb.get("percentual_quantidade_valor", "")),
                    ("Reflexos deferidos:", vb.get("reflexos_deferidos", "")),
                    ("Incidências / particularidades:", vb.get("incidencias_particularidades", "")),
                    ("Deduções / compensações:", vb.get("deducoes_compensacoes", "")),
                    ("Observações para o cálculo:", vb.get("observacoes_calculo", ""))
                ])

        # 5. Atualização e Encargos
        doc.add_heading("5. CRITÉRIOS DE ATUALIZAÇÃO E ENCARGOS", level=2)
        at_data = analysis_data.get("atualizacao_encargos", {})
        t_at = doc.add_table(rows=9, cols=2)
        t_at.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._populate_key_value_table(t_at, [
            ("Juros e correção monetária:", at_data.get("juros_correcao_monetaria", "")),
            ("Termo inicial / marco:", at_data.get("termo_inicial_marco", "")),
            ("FGTS / juros do FGTS:", at_data.get("fgts_juros", "")),
            ("INSS – cota reclamante:", at_data.get("inss_cota_reclamante", "")),
            ("INSS – cota reclamada:", at_data.get("inss_cota_reclamada", "")),
            ("IRRF:", at_data.get("irrf", "")),
            ("Honorários sucumbenciais:", at_data.get("honorarios_sucumbenciais", "")),
            ("Honorários periciais:", at_data.get("honorarios_periciais", "")),
            ("Custas / outras parcelas:", at_data.get("custas_outras", ""))
        ])

        # 6. Pontos de Atenção
        doc.add_heading("6. PONTOS DE ATENÇÃO", level=2)
        pa_data = analysis_data.get("pontos_atencao", {})
        t_pa = doc.add_table(rows=3, cols=2)
        t_pa.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._populate_key_value_table(t_pa, [
            ("Divergências / inconsistências:", pa_data.get("divergencias_inconsistencias", "")),
            ("Limitações / particularidades:", pa_data.get("limitacoes_particularidades", "")),
            ("Orientação específica ao calculista:", pa_data.get("orientacao_especifica_calculista", ""))
        ])

        # 7. Documentos Utilizados
        doc.add_heading("7. DOCUMENTOS / ELEMENTOS UTILIZADOS NA PARAMETRIZAÇÃO", level=2)
        docs_used = analysis_data.get("documentos_utilizados", [])
        t_doc = doc.add_table(rows=1 + max(len(docs_used), 1), cols=3)
        t_doc.alignment = WD_TABLE_ALIGNMENT.CENTER
        for idx, h in enumerate(["Documento", "ID / fls.", "Informação extraída"]):
            cell = t_doc.cell(0, idx)
            cell.text = h
            self._set_cell_header(cell)

        if docs_used:
            for r_idx, d in enumerate(docs_used, start=1):
                t_doc.cell(r_idx, 0).text = str(d.get("documento", ""))
                t_doc.cell(r_idx, 1).text = str(d.get("id_fls", ""))
                t_doc.cell(r_idx, 2).text = str(d.get("informacao_extraida", ""))
        else:
            t_doc.cell(1, 0).text = "Informações extraídas do corpo principal dos autos"
        self._style_table_borders(t_doc)

        out_path = output_dir / f"Resumo_{process_num}.docx"
        doc.save(str(out_path))
        return out_path

    # =========================================================================
    # FORMATAÇÃO XML DAS TABELAS
    # =========================================================================
    def _populate_key_value_table(self, table, data_pairs):
        self._style_table_borders(table)
        for idx, (label, val) in enumerate(data_pairs):
            c_label, c_val = table.cell(idx, 0), table.cell(idx, 1)
            c_label.width = Inches(2.2)
            c_val.width = Inches(4.6)
            
            p_label = c_label.paragraphs[0]
            r_l = p_label.add_run(label)
            r_l.bold = True
            r_l.font.size = Pt(9.5)
            
            p_val = c_val.paragraphs[0]
            r_v = p_val.add_run(str(val) if val else "")
            r_v.font.size = Pt(9.5)

    def _set_cell_header(self, cell):
        shading = parse_xml(r'<w:shd {} w:fill="F2F4F7"/>'.format(nsdecls('w')))
        cell._tc.get_or_add_tcPr().append(shading)
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(0, 51, 102)

    def _style_table_borders(self, table):
        tblPr = table._tbl.tblPr
        borders = parse_xml(
            r'<w:tblBorders {} >'
            r'  <w:top w:val="single" w:sz="4" w:space="0" w:color="D3D3D3"/>'
            r'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="D3D3D3"/>'
            r'  <w:left w:val="none"/>'
            r'  <w:right w:val="none"/>'
            r'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="E0E0E0"/>'
            r'  <w:insideV w:val="none"/>'
            r'</w:tblBorders>'.format(nsdecls('w'))
        )
        tblPr.append(borders)

    def _add_divider(self, doc):
        p = doc.add_paragraph()
        p_border = parse_xml(r'<w:pBdr {}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="003366"/></w:pBdr>'.format(nsdecls('w')))
        p._p.get_or_add_pPr().append(p_border)