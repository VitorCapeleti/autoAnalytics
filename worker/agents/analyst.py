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
from pipeline.excel_builder import ExcelReportBuilder

from schema.schema_params import FichaParametrizacaoSchema

logger = logging.getLogger(__name__)


class AnalystAgent:
    def __init__(self):
        # Local (Ollama - Produção)
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3-lexcalc")
        self.ollama_client = ollama.Client(host=self.ollama_host)
        # Janela e orçamento de saída do modelo local (devem espelhar o Modelfile)
        self.ollama_num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
        self.ollama_num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "3000"))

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
            "Você é um Perito Calculista Trabalhista Sênior (PJe-Calc) de precisão cirúrgica.\n"
            "Sua missão é extrair parâmetros exatos das decisões judiciais para um arquivo de liquidação JSON.\n\n"
            
            "REGRAS DE EXTRAÇÃO ESTRITAS:\n"
            "1. ANÁLISE PRELIMINAR OBRIGATÓRIA: Antes de preencher qualquer lista, escreva sua 'analise_preliminar' localizando no texto a Admissão, Demissão, Função e o Dispositivo da Sentença.\n"
            "2. FIDELIDADE CONTRATUAL: É PROIBIDO usar o valor padrão 'Não informada' se as datas e a função estiverem no 'RELATÓRIO DOS FATOS' ou na Petição/CTPS/TRCT fornecidos.\n"
            "3. O DISPOSITIVO É A LEI: Baseie as 'verbas_deferidas' EXCLUSIVAMENTE no Dispositivo e Fundamentação do juiz. NUNCA extraia dados baseando-se apenas nos pedidos da petição inicial.\n"
            "4. ACOLHIMENTO PARCIAL = DEFERIDO: Se o autor pediu 3 horas e ganhou 1 hora, a verba é 'Procedente em Parte' e DEVE constar em 'verbas_deferidas', extraindo a base de cálculo, divisor e reflexos reais da decisão.\n"
            "5. VERBAS REJEITADAS: Pedidos que o juiz julgou improcedentes vão APENAS para 'verbas_nao_integrantes'. A ação só é 'Totalmente Improcedente' se 100% dos pedidos falharam.\n"
            "6. SEM PLACEHOLDERS: Use apenas os valores finais encontrados no texto. Se o juiz não detalhou um parâmetro como o divisor ou reflexo, escreva 'Não especificado na decisão'. JAMAIS invente parâmetros.\n"
            
            "OBJETIVIDADE MÁXIMA: Siga o JSON Schema rigorosamente.\n\n"
            "EXEMPLO DE PREENCHIMENTO (estrutura de referência — extraia os valores REAIS do processo analisado):\n"
            '"verbas_deferidas": [{\n'
            '  "nome_verba": "Intervalo Intrajornada",\n'
            '  "tipo_procedencia": "Procedente em Parte",\n'
            '  "comando_decisao": "Condeno a reclamada ao pagamento de 30 minutos de intervalo '
            'intrajornada por dia de trabalho superior a 6 horas sem registro de fruição",\n'
            '  "base_calculo": "Salário base do reclamante",\n'
            '  "periodo_apuracao": "08/02/2021 a 05/09/2025",\n'
            '  "divisor": "220",\n'
            '  "percentual_quantidade_valor": "30 minutos diários",\n'
            '  "reflexos_deferidos": ["DSR"],\n'
            '  "criterios_apuracao": "Somente dias com cartão de ponto válido; dedução dos dias não laborados"\n'
            "}]"
        )

    def _ollama_chat(self, **kwargs):
        """
        Chama o Ollama com o modo 'thinking' DESATIVADO (think=False) quando
        suportado: em modelos da família Qwen3 o raciocínio consome todo o
        orçamento de num_predict e devolve o content vazio.
        """
        kwargs.setdefault("think", False)
        try:
            return self.ollama_client.chat(**kwargs)
        except TypeError:
            # Cliente Python do Ollama sem suporte ao parâmetro 'think'
            kwargs.pop("think", None)
            return self.ollama_client.chat(**kwargs)
        except Exception as e:
            # Servidor antigo que rejeita o campo desconhecido
            if "think" in str(e).lower():
                kwargs.pop("think", None)
                return self.ollama_client.chat(**kwargs)
            raise

    @staticmethod
    def _log_ollama_stats(response: Any) -> None:
        """Loga métricas da geração para detectar truncamento/raciocínio rapidamente."""
        logger.info(
            "Ollama stats | prompt_tokens=%s | tokens_gerados=%s | done_reason=%s | thinking_present=%s",
            getattr(response, "prompt_eval_count", "?"),
            getattr(response, "eval_count", "?"),
            getattr(response, "done_reason", "?"),
            bool(getattr(getattr(response, "message", None), "thinking", None)),
        )

    # =========================================================================
    # PARSERS, DESEMBRULHO E CORREÇÃO DE JSON
    # =========================================================================
    @staticmethod
    def _clean_and_parse_json(text: Any) -> Dict[str, Any]:
        """
        Extrai e repara blocos JSON de forma resiliente contra Markdown,
        tags de pensamento (<think>...</think>), ausência de chaves e JSONs
        truncados no meio da geração.
        """
        if text is None:
            raise ValueError("Payload recebido da LLM é nulo (NoneType).")

        if not isinstance(text, str):
            text = str(text)

        text = text.strip()
        if not text:
            raise ValueError("Payload recebido da LLM é uma string vazia.")

        # Remove blocos de raciocínio de modelos "thinking" (<think>...</think>)
        text = re.sub(r'(?i)<think>[\s\S]*?</think>', '', text).strip()
        # Remove tag de abertura órfã (modelo cortado antes de fechar o think)
        text = re.sub(r'(?i)^<think>[\s\S]*$', '', text).strip()

        if "```" in text:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
            if match:
                text = match.group(1).strip()
            else:
                text = re.sub(r'^```(?:json)?\s*', '', text).strip()

        # 3. Localização dos delimitadores
        start = text.find('{')
        if start == -1:
            raise ValueError(f"Caractere inicial '{{' não localizado na resposta: {text[:250]}")

        fragment = text[start:]

        # 4. Tentativa direta no maior bloco aparentemente completo
        end = fragment.rfind('}')
        if end != -1:
            direto = re.sub(r',\s*([\]}])', r'\1', fragment[:end + 1])
            try:
                return json.loads(direto)
            except json.JSONDecodeError:
                pass

        # 5. JSON truncado/irregular: salvamento iterativo preservando objetos completos
        logger.warning("JSON truncado ou irregular na resposta da LLM. Acionando salvamento sintático...")
        salvaged = AnalystAgent._salvage_truncated_json(fragment)
        try:
            return json.loads(salvaged)
        except json.JSONDecodeError as jde:
            raise ValueError(f"JSON malformado ou truncado pela LLM ({jde}): {salvaged[:350]}")

    @staticmethod
    def _close_open_structures(fragment: str) -> str:
        """Fecha aspas abertas e empilha/fecha chaves e colchetes pendentes."""
        if len(re.findall(r'(?<!\\)"', fragment)) % 2 != 0:
            fragment += '"'
        stack = []
        in_str = False
        for char in fragment:
            if char == '"':
                in_str = not in_str
            elif not in_str:
                if char in ('{', '['):
                    stack.append(char)
                elif char == '}' and stack and stack[-1] == '{':
                    stack.pop()
                elif char == ']' and stack and stack[-1] == '[':
                    stack.pop()
        for opener in reversed(stack):
            fragment += '}' if opener == '{' else ']'
        return fragment

    @staticmethod
    def _salvage_truncated_json(fragment: str) -> str:
        """
        Recupera o máximo possível de um JSON truncado no meio da geração.
        Se o corte caiu no meio de uma chave sem valor (ex: {"periodo_apa),
        retrocede iterativamente até o último par chave-valor completo,
        preservando todas as verbas/objetos já emitidos por inteiro.
        """
        # 1. Descarta chave pendurada sem valor no final (ex: , "periodo_apa)
        fragment = re.sub(r'[,\{]\s*"[^"\\]*"?\s*:?\s*$', '', fragment)

        text = fragment.rstrip().rstrip(',')
        for _ in range(100):
            candidate = AnalystAgent._close_open_structures(text)
            candidate = re.sub(r',\s*([\]}])', r'\1', candidate)
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                # Retrocede para o último separador estrutural completo
                cut = text.rfind(',')
                if cut != -1:
                    text = text[:cut]
                    continue
                cut = max(text.rfind('}'), text.rfind(']'))
                if cut != -1:
                    text = text[:cut + 1]
                    continue
                raise ValueError("Não foi possível salvar nenhum objeto válido do JSON truncado.")
        raise ValueError("Limite de iterações de salvamento de JSON excedido.")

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
            
            "verbanaointegrante": "verbas_nao_integrantes",
            "verbasnaointegrantes": "verbas_nao_integrantes",
            "verbas_nao_integrantes": "verbas_nao_integrantes",

            "resultadoacao": "resultado_acao",
            "resultado_da_acao": "resultado_acao",
            "motivoimprocedenciatotal": "motivo_improcedencia_total",

            "requercartaoponto": "requer_cartao_ponto",
            "requerfichafinanceira": "requer_ficha_financeira",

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
            if target_key in ("verbas_deferidas", "verbas_nao_integrantes", "decisoes_fundamentadoras", "documentos_utilizados"):
                if isinstance(v, dict):
                    v = [v]
                elif not isinstance(v, list):
                    v = []
            normalized[target_key] = v

        return normalized

    def _self_heal_json(self, raw_bad_output: str, error_details: str, exec_mode: str = "openrouter") -> Dict[str, Any]:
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

        if exec_mode in ("test", "openrouter") and self.openrouter_api_key:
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
                "max_tokens": 8192,
                "response_format": {"type": "json_object"}
            }
            resp = requests.post(self.openrouter_url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            fixed_text = resp.json()["choices"][0]["message"]["content"]
        else:
            # Auto-correção na GPU local (Ollama)
            resp = self._ollama_chat(
                model=self.ollama_model,
                messages=[
                    {"role": "system", "content": heal_system},
                    {"role": "user", "content": heal_prompt}
                ],
                format="json",
                options={
                    "temperature": 0.0,
                    "num_ctx": self.ollama_num_ctx,
                    "num_predict": self.ollama_num_predict
                }
            )
            fixed_text = resp["message"]["content"]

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

        # Relatório dos fatos extraído deterministicamente da sentença:
        # fonte primária de admissão, demissão, função e remuneração.
        relatorio = (meta.get("relatorio_fatos") or "").strip()
        bloco_relatorio = (
            f"=== RELATÓRIO DA SENTENÇA (DADOS CONTRATUAIS OFICIAIS) ===\n"
            f"{relatorio[:2500]}\n\n"
        ) if relatorio else ""

        return (
            f"=== DADOS CADASTRAIS DO PROCESSO ===\n"
            f"Processo CNJ: {meta.get('numero_processo', process_num)}\n"
            f"Autor / Reclamante: {meta.get('reclamante', 'N/A')}\n"
            f"Réu / Reclamada: {meta.get('reclamada', 'N/A')}\n"
            f"Órgão Julgador: {meta.get('vara_trt', 'N/A')}\n"
            f"Data de Ajuizamento: {meta.get('data_ajuizamento', 'N/A')}\n\n"
            f"{bloco_relatorio}"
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
        catalogo_pecas: Optional[List[Dict[str, Any]]] = None,
        context_texto: str = ""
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

        # Fill-in determinístico: se a LLM deixou os dados contratuais com o valor
        # padrão ("Não informada"), usa a extração por regex do relatório da sentença.
        # A LLM tem precedência quando produziu conteúdo real.
        contrato_extraido = meta.get("contrato_extraido") or {}
        if contrato_extraido:
            contrato = data.setdefault("contrato", {})
            PADROES_VAZIOS = {"", "n/a", "não informada", "não informado", "não informado nos autos decisórios", "não informada nos autos decisórios"}
            for campo, valor in contrato_extraido.items():
                atual = str(contrato.get(campo, "") or "").strip().lower()
                if valor and atual in PADROES_VAZIOS:
                    contrato[campo] = valor
                    logger.info(f"Campo contratual '{campo}' preenchido deterministicamente: {valor}")

        data = self._reconcile_ids_and_fls(data, catalogo_pecas)
        return self._enforce_business_rules(data, context_texto=context_texto)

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
        pre_meta: Optional[Dict[str, str]] = None,
        catalogo_pecas: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        logger.info(f"Analyst: Inferência remota OpenRouter ({self.openrouter_model})...")
        if not self.openrouter_api_key:
            logger.error("OPENROUTER_API_KEY ausente.")
            return self._fallback_data(process_num, "OPENROUTER_API_KEY não configurada")

        user_prompt = self._build_context_with_preamble(context, process_num, pre_meta, catalogo_pecas)
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://lexcalc.local",
            "X-Title": "LexCalc"
        }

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
            "temperature": 0.0,
            "max_tokens": 8192,
            "response_format": {"type": "json_object"},
            "reasoning": {"effort": "none", "exclude": True}
        }

        try:
            resp = requests.post(self.openrouter_url, headers=headers, json=payload, timeout=180)

            # Modelos free podem rejeitar 'response_format' ou 'reasoning' (HTTP 400):
            # repete a chamada uma única vez com o payload mínimo compatível.
            if resp.status_code == 400:
                logger.warning("OpenRouter rejeitou payload estendido (HTTP 400). Retentando em modo compatibilidade...")
                payload_min = {
                    "model": payload["model"],
                    "messages": payload["messages"],
                    "temperature": 0.0,
                    "max_tokens": 8192
                }
                resp = requests.post(self.openrouter_url, headers=headers, json=payload_min, timeout=180)

            if resp.status_code != 200:
                logger.error(f"OpenRouter retornou HTTP {resp.status_code}: {resp.text}")
                return self._fallback_data(process_num, f"OpenRouter HTTP {resp.status_code}: {resp.text[:250]}")

            res_json = resp.json()
            if "error" in res_json:
                err_msg = res_json["error"].get("message") if isinstance(res_json["error"], dict) else str(res_json["error"])
                logger.error(f"OpenRouter reportou erro interno: {err_msg}")
                return self._fallback_data(process_num, f"OpenRouter API Error: {err_msg}")

            choices = res_json.get("choices", [])
            if not choices:
                logger.error(f"OpenRouter retornou choices vazias: {res_json}")
                return self._fallback_data(process_num, "OpenRouter retornou choices vazias")

            msg = choices[0].get("message", {})
            finish_reason = choices[0].get("finish_reason")

            # Captura do conteúdo final. NUNCA usar msg['reasoning'] como fonte:
            # é prosa de raciocínio, não JSON do schema.
            raw_output = msg.get("content") or msg.get("text") or ""

            # Fallback se respondeu via tool_calls
            if not raw_output and msg.get("tool_calls"):
                raw_output = msg["tool_calls"][0]["function"].get("arguments") or ""

            if not raw_output or not str(raw_output).strip():
                logger.error(
                    f"OpenRouter devolveu content nulo/vazio. "
                    f"finish_reason: '{finish_reason}', refusal: '{msg.get('refusal')}', "
                    f"reasoning_present: {bool(msg.get('reasoning'))}. Resposta: {msg}"
                )
                return self._fallback_data(process_num, f"OpenRouter content vazio (finish_reason: {finish_reason})")

            try:
                dict_data = self._clean_and_parse_json(raw_output)
                dict_data = self._unwrap_root_dict(dict_data)
                validated = FichaParametrizacaoSchema.model_validate(dict_data)
            except (ValueError, ValidationError) as val_err:
                # Recupera o self-heal de produção: tenta corrigir o JSON antes de desistir
                logger.warning(f"Falha de parse/validação remota: {val_err}. Acionando auto-correção...")
                try:
                    fixed_dict = self._self_heal_json(raw_output, str(val_err), exec_mode="openrouter")
                    validated = FichaParametrizacaoSchema.model_validate(fixed_dict)
                except Exception as heal_err:
                    logger.error(f"Auto-correção remota falhou: {heal_err}", exc_info=True)
                    return self._fallback_data(process_num, f"Erro remoto: {heal_err}")

            data = validated.model_dump()
            return self._apply_post_processing(data, pre_meta, catalogo_pecas, context_texto=context)

        except Exception as e:
            logger.error(f"Falha no processamento OpenRouter: {e}", exc_info=True)
            return self._fallback_data(process_num, str(e))

    def analyze_groq(
        self,
        context: str,
        process_num: str,
        pre_meta: Optional[Dict[str, str]] = None,
        catalogo_pecas: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Executa inferência no Groq (via SDK oficial ou fallback HTTP requests).
        Suporta modelos da família Qwen com baixíssima latência.
        """
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY não foi configurada nas variáveis de ambiente.")

        logger.info(f"Analyst: Inferência remota Groq ({self.groq_model})...")

        user_prompt = self._build_context_with_preamble(context, process_num, pre_meta, catalogo_pecas)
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
                    max_completion_tokens=8192,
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
                "max_tokens": 8192,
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

        # Parse, validação e pós-processamento (o método anteriormente não retornava nada)
        try:
            dict_data = self._clean_and_parse_json(raw_output)
            dict_data = self._unwrap_root_dict(dict_data)
            validated = FichaParametrizacaoSchema.model_validate(dict_data)
            data = validated.model_dump()
            return self._apply_post_processing(data, pre_meta, catalogo_pecas, context_texto=context)
        except Exception as parse_err:
            logger.error(f"Falha ao interpretar saída do Groq: {parse_err}", exc_info=True)
            return self._fallback_data(process_num, str(parse_err))

    # =========================================================================
    # INFERÊNCIA LOCAL (OLLAMA NA RTX 3060)
    # =========================================================================
    def _enforce_business_rules(self, data: Dict[str, Any], context_texto: str = "") -> Dict[str, Any]:
        """
        Regras de negócio e blindagem contra falsos negativos de procedência parcial.
        """
        verbas = data.get("verbas_deferidas", [])
        upper_context = context_texto.upper()

        # Honorários de sucumbência NÃO são verba de mérito da aba Parâmetros:
        # se a LLM os listou como verba, realocar para o campo próprio de encargos.
        verbas_limpas = []
        for vb in verbas:
            nome = str(vb.get("nome_verba", "")).lower()
            if "honorário" in nome or "honorario" in nome:
                enc = data.setdefault("atualizacao_encargos", {})
                atual = str(enc.get("honorarios_sucumbenciais", "")).strip()
                if atual in ("", "N/A", "n/a"):
                    partes = [
                        str(vb.get("comando_decisao", "") or "").strip(),
                        str(vb.get("percentual_quantidade_valor", "") or "").strip()
                    ]
                    texto_honorario = " | ".join(p for p in partes if p and p.lower() not in ("n/a", "não especificado na decisão"))
                    enc["honorarios_sucumbenciais"] = texto_honorario or vb.get("nome_verba", "Conforme decisão judicial")
                logger.info(f"Verba '{vb.get('nome_verba')}' realocada para honorarios_sucumbenciais.")
                continue
            verbas_limpas.append(vb)
        if len(verbas_limpas) != len(verbas):
            data["verbas_deferidas"] = verbas_limpas
            verbas = verbas_limpas

        marcadores_condenacao = [
            "PROCEDENTE EM PARTE", "PROCEDENTES EM PARTE", "ACOLHO EM PARTE",
            "JULGO PARCIALMENTE PROCEDENTE", "CONDENO A RECLAMADA", "CONDENO O RECLAMADO",
            "DEFIRO O PAGAMENTO", "CONDENAR A RECLAMADA"
        ]
        houve_condenacao = any(m in upper_context for m in marcadores_condenacao)

        # Se existem verbas deferidas ou se o juiz condenou expressamente no texto:
        if len(verbas) > 0 or houve_condenacao:
            if houve_condenacao and len(verbas) == 0:
                logger.error(
                    "BLINDAGEM ACIONADA: o texto decisório contém condenação expressa, "
                    "mas a LLM retornou 'verbas_deferidas' vazia. O resultado foi corrigido "
                    "para 'Procedente em Parte', porém as verbas precisam de revisão manual."
                )
            data["resultado_acao"] = "Procedente em Parte"
            data["motivo_improcedencia_total"] = ""
        elif data.get("resultado_acao", "").strip().lower() != "totalmente improcedente" and len(verbas) == 0:
            # Sem verbas e sem marcador de condenação: se a LLM não marcou improcedência
            # mas também não extraiu nada, mantemos o resultado declarado pelo modelo.
            logger.warning(
                f"LLM retornou resultado_acao='{data.get('resultado_acao')}' sem verbas deferidas "
                "e sem marcadores de condenação no texto."
            )

        # Flags para o Digitador (Typist)
        ponto_keywords = {
            "hora extra", "horas extras", "sobrejornada", "suplementar", "extraordinaria",
            "adicional noturno", "intervalo intrajornada", "intervalo interjornada",
            "banco de horas", "jornada", "dsr", "repouso semanal"
        }

        necessita_ponto = False
        for vb in verbas:
            txt = f"{vb.get('nome_verba', '')} {vb.get('comando_decisao', '')} {vb.get('criterios_apuracao', '')}".lower()
            if any(kw in txt for kw in ponto_keywords):
                necessita_ponto = True
                break

        data["requer_cartao_ponto"] = bool(data.get("requer_cartao_ponto") or necessita_ponto)
        data["requer_digitacao"] = data["requer_cartao_ponto"]

        # Flag de Ficha Financeira
        if any("diferen" in str(v.get("nome_verba", "")).lower() or "salari" in str(v.get("nome_verba", "")).lower() for v in verbas):
            data["requer_ficha_financeira"] = True

        return data

    
    def analyze_local(
        self,
        context: str,
        process_num: str,
        pre_meta: Optional[Dict[str, str]] = None,
        catalogo_pecas: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        logger.info(f"Analyst: Inferência local Ollama ({self.ollama_model})...")
        user_prompt = self._build_context_with_preamble(context, process_num, pre_meta, catalogo_pecas)

        raw = ""
        try:
            response = self._ollama_chat(
                model=self.ollama_model,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                format=FichaParametrizacaoSchema.model_json_schema(),
                think=False,
                options={
                    "temperature": 0.05,
                    "top_p": 0.1,
                    "repeat_penalty": 1.0,
                    # Espelham o Modelfile (sobrescrevíveis por env para tuning sem deploy)
                    "num_ctx": self.ollama_num_ctx,
                    "num_predict": self.ollama_num_predict
                }
            )
            self._log_ollama_stats(response)
            raw = response['message']['content']

            # Guarda de content vazio: se o modelo gastou tudo "pensando", o
            # raciocínio fica em message.thinking e o JSON nunca é emitido.
            if not raw.strip() and getattr(response.message, "thinking", None):
                logger.error(
                    "Ollama devolveu content vazio com raciocínio presente — o modelo "
                    "consumiu o num_predict em 'thinking'. Considere modelo não-reasoning "
                    "ou aumente OLLAMA_NUM_PREDICT."
                )

            try:
                parsed = FichaParametrizacaoSchema.model_validate_json(raw)
            except (ValueError, ValidationError) as val_err:
                logger.warning(f"Validação local falhou ({val_err}). Tentando reparo/self-heal...")
                try:
                    repaired = self._unwrap_root_dict(self._clean_and_parse_json(raw))
                    parsed = FichaParametrizacaoSchema.model_validate(repaired)
                except (ValueError, ValidationError):
                    healed = self._self_heal_json(raw, str(val_err), exec_mode="production")
                    parsed = FichaParametrizacaoSchema.model_validate(healed)

            data = parsed.model_dump()
            return self._apply_post_processing(data, pre_meta, catalogo_pecas, context_texto=context)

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
        """Entrypoint unificado com repasse obrigatório de pre_meta e catalogo_pecas em todos os modos."""
        exec_mode = mode or os.getenv("EXECUTION_MODE", "production").lower()
        if exec_mode in ("test", "openrouter"):
            return self.analyze_openrouter(context, process_num, pre_meta=pre_meta, catalogo_pecas=catalogo_pecas)
            #return self.analyze_groq(context, process_num, pre_meta=pre_meta, catalogo_pecas=catalogo_pecas)
        return self.analyze_local(context, process_num, pre_meta=pre_meta, catalogo_pecas=catalogo_pecas)

    def _fallback_data(self, process_num: str, error_msg: str) -> Dict[str, Any]:
        fallback = FichaParametrizacaoSchema(
            identificacao={"numero_processo": process_num, "fase_processual": "ERRO_ANALISE"},
            contrato={},
            verbas_deferidas=[],
            verbas_nao_integrantes=[],
            atualizacao_encargos={},
            documentos_utilizados=[],
            resultado_acao="Erro na Análise Automatizada",
            motivo_improcedencia_total=f"Falha na análise LLM: {error_msg}",
            requer_cartao_ponto=False,
            requer_ficha_financeira=False
        )
        return fallback.model_dump()

    # =========================================================================
    # GERAÇÃO DOCX
    # =========================================================================
    def generate_report(self, data: Dict[str, Any], process_num: str, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)

        verbas_deferidas = data.get("verbas_deferidas", [])
        is_improcedente = (
            data.get("resultado_acao", "").strip().lower() == "totalmente improcedente"
        )

        if is_improcedente and len(verbas_deferidas) == 0:
            parecer_path = output_dir / f"Parecer_Improcedencia_{process_num}.txt"
            motivo = data.get("motivo_improcedencia_total") or "Ação julgada integralmente improcedente. Absolvição total da reclamada."
            
            parecer_texto = (
                f"PARECER TÉCNICO DE IMPROCEDÊNCIA\n"
                f"Processo: {process_num}\n"
                f"Reclamante: {data.get('identificacao', {}).get('reclamante', 'N/A')}\n"
                f"Reclamada: {data.get('identificacao', {}).get('reclamada', 'N/A')}\n\n"
                f"CONCLUSÃO:\n{motivo}\n"
            )
            parecer_path.write_text(parecer_texto, encoding="utf-8")
            logger.info(f"Analyst: Parecer de improcedência gerado em {parecer_path}")
            return parecer_path

        xlsx_path = output_dir / f"Resumo_Parametros_{process_num}.xlsx"
        ExcelReportBuilder.build_initial_summary(data, xlsx_path)
        logger.info(f"Analyst: Planilha de parâmetros XLSX gerada com sucesso em {xlsx_path}")
        return xlsx_path
