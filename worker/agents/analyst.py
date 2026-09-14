import os
import re
import json
import logging
import requests
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import ollama
from groq import Groq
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

        # Configurações do Groq
        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.groq_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
        self.groq_client = Groq(api_key=self.groq_api_key) if (Groq and self.groq_api_key) else None

    @property
    def _system_prompt(self) -> str:
        return (
            "Você é um Perito Calculista da Justiça do Trabalho encarregado de preencher a Ficha de Parametrização.\n"
            "Sua análise deve se basear ESTRITAMENTE nos documentos contidos nas tags <sentenca_integral> e <acordaos_e_reformas_recursais>.\n\n"
            "DIRETRIZES CONTRA ALUCINAÇÃO:\n"
            "1. REGRA DE PROCEDÊNCIA: Preencha a lista 'verbas_deferidas' SOMENTE com verbas expressamente CONDENADAS ou JULGADAS PROCEDENTES. Se um pedido foi julgado IMPROCEDENTE ou INDEFERIDO na fundamentação, NÃO o inclua na lista.\n"
            "2. PARÂMETROS REAIS: Extraia a 'base_calculo', 'percentual_quantidade_valor' e 'reflexos_deferidos' diretamente dos capítulos de fundamentação da sentença. Se a decisão não fixar um parâmetro, preencha com 'Critério legal / não especificado'. NUNCA invente reflexos ou percentuais.\n"
            "3. FIDELIDADE CONTRATUAL: Extraia admissão, demissão e último salário do relatório dos fatos da sentença. Se ausente, preencha 'Não informado nos autos decisórios'.\n"
            "4. OBJETIVIDADE: Seja telegráfico e direto. Responda apenas com o JSON Schema solicitado."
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

    def _build_context_with_preamble(
        self, 
        context: str, 
        process_num: str, 
        pre_meta: Optional[Dict[str, str]],
        catalogo_pecas: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        meta = pre_meta or {}
        
        linhas_catalogo = []
        if catalogo_pecas:
            for p in catalogo_pecas:
                linhas_catalogo.append(f"- Peça: '{p['titulo']}' - ID_FLS: 'ID {p['pje_id']} | {p['fls']}'")
        bloco_catalogo = "\n".join(linhas_catalogo) if linhas_catalogo else "Não disponível."

        return (
            f"=== DADOS CADASTRAIS DO PROCESSO ===\n"
            f"Processo CNJ: {meta.get('numero_processo', process_num)}\n"
            f"Autor / Reclamante: {meta.get('reclamante', 'N/A')}\n"
            f"Réu / Reclamada: {meta.get('reclamada', 'N/A')}\n"
            f"Órgão Julgador: {meta.get('vara_trt', 'N/A')}\n"
            f"Data de Ajuizamento: {meta.get('data_ajuizamento', 'N/A')}\n\n"
            f"=== TABELA OFICIAL DE PEÇAS E IDENTIFICADORES ===\n"
            f"Preencha 'documento' com o nome da Peça e 'id_fls' com o ID_FLS correspondente:\n"
            f"{bloco_catalogo}\n\n"
            f"=== CORPO DAS DECISÕES JUDICIAIS ===\n"
            f"{context}\n\n"
            f"Preencha a Ficha de Parametrização no schema solicitado utilizando rigorosamente os pares de Peça e ID_FLS acima."
        )
    def _apply_post_processing(
        self, 
        data: Dict[str, Any], 
        pre_meta: Optional[Dict[str, str]],
        catalogo_pecas: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        meta = pre_meta or {}
        id_data = data.setdefault("identificacao", {})

        if meta.get("numero_processo"):
            id_data["numero_processo"] = meta["numero_processo"]
        if meta.get("vara_trt") and meta["vara_trt"] != "N/A":
            id_data["vara_trt"] = meta["vara_trt"]
        if meta.get("reclamante") and meta["reclamante"] != "N/A":
            id_data["reclamante"] = meta["reclamante"]
        if meta.get("reclamada") and meta["reclamada"] != "N/A":
            id_data["reclamada"] = meta["reclamada"]
        if meta.get("data_ajuizamento") and meta["data_ajuizamento"] != "N/A":
            id_data["data_ajuizamento"] = meta["data_ajuizamento"]
        
        id_data["fase_processual"] = meta.get("fase_processual", "Fase de Conhecimento")

        data = self._reconcile_ids_and_fls(data, catalogo_pecas)
        return self._enforce_business_rules(data)

    @staticmethod
    def _reconcile_ids_and_fls(
        data: Dict[str, Any], 
        catalogo_pecas: Optional[List[Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """
        Garante precisão cirúrgica BIDIRECIONAL:
        1. Se tem o ID mas faltou o documento -> Preenche o documento pelo ID.
        2. Se tem o documento mas faltou o ID -> Preenche o ID pelo documento.
        3. Se o modelo inverteu os campos -> Desinverte automaticamente.
        """
        if not catalogo_pecas:
            return data

        # Helpers de busca
        def buscar_por_id(texto_id: str) -> Optional[Dict[str, Any]]:
            if not texto_id:
                return None
            texto_limpo = texto_id.lower().replace("id", "").replace(":", "").strip()
            for p in catalogo_pecas:
                pid = p.get("pje_id", "").lower().strip()
                if pid and (pid in texto_limpo or pid in texto_id.lower()):
                    return p
            return None

        def buscar_por_titulo(texto_tit: str) -> Optional[Dict[str, Any]]:
            if not texto_tit or texto_tit.lower() in ("peça processual", "documento", "documento diverso", "n/a", ""):
                return None
            t_norm = texto_tit.lower().strip()
            for p in catalogo_pecas:
                p_tit = p.get("titulo", "").lower().strip()
                if t_norm in p_tit or p_tit in t_norm:
                    return p
            return None

        GENERIC_NAMES = {"peça processual", "documento", "documento diverso", "n/a", "", "decisao", "ato"}

        # 1. Reconciliação em 'decisoes_fundamentadoras' (Seção 3)
        for dec in data.get("decisoes_fundamentadoras", []):
            ato = dec.get("ato_processual", "").strip()
            id_ref = dec.get("id_referencia", "").strip()

            # Caso A: Inversão (o modelo colocou a hash do ID dentro do campo 'ato_processual')
            if re.search(r'\b[0-9a-f]{7}\b', ato.lower()):
                peca = buscar_por_id(ato)
                if peca:
                    dec["ato_processual"] = peca["titulo"]
                    dec["id_referencia"] = f"ID {peca['pje_id']} ({peca['fls']})"
                    continue

            # Caso B: Tem o ID, mas o ato está genérico ou vazio
            if id_ref and (not ato or ato.lower() in GENERIC_NAMES):
                peca = buscar_por_id(id_ref)
                if peca:
                    dec["ato_processual"] = peca["titulo"]
                    dec["id_referencia"] = f"ID {peca['pje_id']} ({peca['fls']})"

            # Caso C: Tem o ato, mas faltou o ID
            elif ato and (not id_ref or id_ref.lower() in ("n/a", "")):
                peca = buscar_por_titulo(ato)
                if peca:
                    dec["id_referencia"] = f"ID {peca['pje_id']} ({peca['fls']})"

        # 2. Reconciliação em 'documentos_utilizados' (Seção 6)
        docs_utilizados = data.get("documentos_utilizados", [])
        
        # Se a lista veio vazia, popula diretamente com as peças essenciais
        if not docs_utilizados:
            for p in catalogo_pecas:
                tit = p["titulo"].lower()
                if any(k in tit for k in ["senten", "acord", "embargos", "cartao", "ponto", "registro", "ctps", "inicial", "contestacao"]):
                    docs_utilizados.append({
                        "documento": p["titulo"],
                        "id_fls": f"ID {p['pje_id']} | {p['fls']}",
                        "informacao_extraida": "Base documental da parametrização"
                    })
            data["documentos_utilizados"] = docs_utilizados
        else:
            for doc in docs_utilizados:
                nome = doc.get("documento", "").strip()
                id_fls = doc.get("id_fls", "").strip()

                # Caso A: Inversão (o modelo colocou a hash do ID dentro de 'documento')
                if re.search(r'\b[0-9a-f]{7}\b', nome.lower()):
                    peca = buscar_por_id(nome)
                    if peca:
                        doc["documento"] = peca["titulo"]
                        doc["id_fls"] = f"ID {peca['pje_id']} | {peca['fls']}"
                        continue

                # Caso B: Tem o ID preenchido, mas o nome do documento ficou genérico ou vazio
                if id_fls and (not nome or nome.lower() in GENERIC_NAMES):
                    peca = buscar_por_id(id_fls)
                    if peca:
                        doc["documento"] = peca["titulo"]
                        doc["id_fls"] = f"ID {peca['pje_id']} | {peca['fls']}"

                # Caso C: Tem o nome do documento, mas faltou o ID
                elif nome and (not id_fls or id_fls.lower() in ("n/a", "")):
                    peca = buscar_por_titulo(nome)
                    if peca:
                        doc["id_fls"] = f"ID {peca['pje_id']} | {peca['fls']}"

        return data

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

    def analyze_groq(
        self, 
        context: str, 
        process_num: str, 
        pre_meta: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Executa inferência no Groq (via SDK oficial ou fallback HTTP requests).
        Suporta modelos da família Qwen com baixíssima latência.
        """
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY não foi configurada nas variáveis de ambiente.")

        logger.info(f"Analyst: Inferência remota Groq ({self.groq_model})...")

        user_prompt = self._build_context_with_preamble(context, process_num, pre_meta)
        schema_json = json.dumps(FichaParametrizacaoSchema.model_json_schema(), ensure_ascii=False)

        system_instructions = (
            f"{self._system_prompt}\n\n"
            f"SCHEMA JSON OBRIGATÓRIO:\n{schema_json}"
        )

        raw_output = ""

        if self.groq_client:
            try:
                completion = self.groq_client.chat.completions.create(
                    model=self.groq_model,
                    messages=[
                        {"role": "system", "content": system_instructions},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.0,
                    max_completion_tokens=4096,
                    response_format={"type": "json_object"}
                )
                message = completion.choices[0].message
                raw_output = getattr(message, "content", "") or ""
            except Exception as sdk_err:
                logger.warning(f"SDK Groq falhou ou indisponível ({sdk_err}). Tentando via endpoint REST...")
                raw_output = ""

        if not raw_output:
            headers = {
                "Authorization": f"Bearer {self.groq_api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": self.groq_model,
                "messages": [
                    {"role": "system", "content": system_instructions},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.0,
                "max_tokens": 4096,
                "response_format": {"type": "json_object"}
            }
            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=120
                )
                if resp.status_code != 200:
                    logger.error(f"Groq API HTTP {resp.status_code}: {resp.text}")
                    resp.raise_for_status()

                choice = resp.json()["choices"][0]["message"]
                raw_output = choice.get("content") or choice.get("text") or ""
            except Exception as req_err:
                logger.error(f"Falha na requisição REST Groq: {req_err}", exc_info=True)
                return self._fallback_data(process_num, str(req_err))

    # =========================================================================
    # INFERÊNCIA LOCAL (OLLAMA NA RTX 3060)
    # =========================================================================
    def _enforce_business_rules(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Ativação determinística da digitação baseada nas verbas procedentes consolidadas."""
        ponto_keywords = {
            "hora extra", "horas extras", "sobrejornada", "suplementar", "extraordinaria",
            "adicional noturno", "intervalo intrajornada", "intervalo interjornada",
            "art. 71", "art. 66", "art. 384", "banco de horas", "cartao de ponto",
            "espelho de ponto", "jornada", "dsr", "repouso semanal"
        }

        verbas = data.get("verbas_deferidas", [])
        necessita_ponto = False

        for vb in verbas:
            texto_verba = f"{vb.get('nome_verba', '')} {vb.get('comando_decisao', '')}".lower()
            if any(kw in texto_verba for kw in ponto_keywords):
                necessita_ponto = True
                break

        data["requer_digitacao"] = bool(data.get("requer_digitacao") or necessita_ponto)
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
            # Opções rigorosamente calibradas para deter alucinações no Qwen 14B
            response = self.ollama_client.chat(
                model=self.ollama_model,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                format=FichaParametrizacaoSchema.model_json_schema(),
                options={
                    "temperature": 0.0,
                    "top_p": 0.1,
                    "repeat_penalty": 1.15,
                    "num_ctx": 8192,
                    "num_predict": 1500
                }
            )
            raw = response['message']['content']
            parsed = FichaParametrizacaoSchema.model_validate_json(raw)
            data = parsed.model_dump()
            return self._apply_post_processing(data, pre_meta)

        except Exception as e:
            logger.error(f"Erro na inferência local Ollama: {e}", exc_info=True)
            return self._fallback_data(process_num, str(e))

    def analyze(
        self, 
        context: str, 
        process_num: str, 
        mode: Optional[str] = None,
        pre_meta: Optional[Dict[str, str]] = None,
        catalogo_pecas: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Entrypoint unificado com suporte obrigatório a pre_meta em ambos os modos."""
        exec_mode = mode or os.getenv("EXECUTION_MODE", "production").lower()
        if exec_mode in ("test", "openrouter"):
            return self.analyze_openrouter(context, process_num, pre_meta=pre_meta)
            #return self.analyze_groq(context, process_num, pre_meta=pre_meta)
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