import json
import os
import re
import io
import logging
import requests
import pandas as pd
from typing import List, Optional, Dict, Any
from pathlib import Path
import ollama

logger = logging.getLogger(__name__)

COLUNAS_CARTAO = [
    "Data",
    "Entrada1", "Saída1",
    "Entrada2", "Saída2",
    "Entrada3", "Saída3",
    "Entrada4", "Saída4",
    "Entrada5", "Saída5",
    "Entrada6", "Saída6"
]
COLUNAS_HORARIOS = COLUNAS_CARTAO[1:]

class TypistAgent:
    def __init__(self):
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3-lexcalc")
        self.ollama_client = ollama.Client(host=self.ollama_host)

        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", os.getenv("AI_API_KEY", ""))
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", os.getenv("AI_MODEL_NAME", "meta-llama/llama-3.3-70b-instruct:free"))
        self.openrouter_url = "https://openrouter.ai/api/v1/chat/completions"

    # =========================================================================
    # 1. FAST-PATH DETERMINÍSTICO PARA GRANDES VOLUMES (50+ PÁGINAS EM < 0.5s)
    # =========================================================================
    @staticmethod
    def _mask_header_dates(text: str) -> str:
        """
        Substitui datas contidas em linhas de cabeçalho por 'XX/XX/XXXX'
        para evitar que 'Data de Emissão' ou 'Período' criem linhas falsas sem batidas.
        """
        lines = text.split("\n")
        cleaned = []
        header_kw = re.compile(
            r'(?i)(?:emiss[aã]o|admiss[aã]o|demiss[aã]o|nascimento|impresso\s+em|'
            r'per[ií]odo\s+de|vig[eê]ncia|folha\s*:\s*\d+|relat[oó]rio|espelho\s+de\s+ponto)'
        )
        for line in lines:
            if header_kw.search(line):
                line = re.sub(r'\b\d{2}/\d{2}/\d{4}\b', 'XX/XX/XXXX', line)
            cleaned.append(line)
        return "\n".join(cleaned)

    @classmethod
    def _try_deterministic_parse(cls, text: str) -> List[Dict[str, str]]:
        """
        Varredura sequencial em streaming: localiza datas reais de calendário e
        captura até 12 horários (HH:MM) para Entrada1..Saída6.
        """
        safe_text = cls._mask_header_dates(text)

        date_pattern = re.compile(r'\b(\d{2}/\d{2}/\d{4})\b')
        time_pattern = re.compile(r'\b([012]?\d:[0-5]\d)\b')

        date_matches = list(date_pattern.finditer(safe_text))
        if not date_matches:
            return []

        registros = []
        total_dates = len(date_matches)

        for i in range(total_dates):
            current_date = date_matches[i].group(1)
            start_pos = date_matches[i].end()
            
            if i + 1 < total_dates:
                end_pos = min(date_matches[i + 1].start(), start_pos + 450)
            else:
                end_pos = min(start_pos + 450, len(safe_text))

            window_text = safe_text[start_pos:end_pos]
            times = time_pattern.findall(window_text)

            # Normaliza horários para formato HH:MM
            formatted_times = []
            for t in times:
                parts = t.split(":")
                formatted_times.append(f"{int(parts[0]):02d}:{parts[1]}")

            # Inicializa a linha com 13 colunas
            row_dict: Dict[str, str] = {"Data": current_date}
            for idx, col in enumerate(COLUNAS_HORARIOS):
                row_dict[col] = formatted_times[idx] if idx < len(formatted_times) else ""

            registros.append(row_dict)

        return registros

    # =========================================================================
    # 2. MOTOR PRINCIPAL
    # =========================================================================
    def process_tabular_data(
        self, 
        text_context: str, 
        process_num: str, 
        output_dir: Path, 
        mode: Optional[str] = None
    ) -> List[Path]:
        exec_mode = mode or os.getenv("EXECUTION_MODE", "production").lower()
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / f"Planilha_{process_num}.csv"
        xlsx_path = output_dir / f"Planilha_{process_num}.xlsx"

        if not text_context.strip():
            logger.warning(f"Typist: Texto tabular vazio para {process_num}.")
            self._save_empty_sheets(csv_path, xlsx_path)
            return [csv_path, xlsx_path]

        fast_records = self._try_deterministic_parse(text_context)
        
        valid_punches = sum(1 for r in fast_records if r["Entrada1"] != "")
        density = (valid_punches / len(fast_records)) if fast_records else 0.0

        if len(fast_records) >= 15 and density >= 0.25:
            logger.info(
                f"Typist Fast-Path VÁLIDO: {len(fast_records)} dias mapeados "
                f"({valid_punches} com batidas de ponto identificadas). "
                f"Processamento completo de todo o histórico sem uso de tokens."
            )
            df = pd.DataFrame(fast_records)[COLUNAS_CARTAO]
            return self._export_dataframes(df, csv_path, xlsx_path, output_dir)

        # 2. Fallback para LLM (Micro-Lotes CSV) caso o texto venha com layout não-padrão
        logger.warning(
            f"Typist Fast-Path insuficiente (Densidade: {density:.1%}). "
            f"Acionando inferência em micro-lotes estruturados..."
        )

        header_str = ";".join(COLUNAS_CARTAO)
        system_prompt = (
            "Você é um Digitador Pericial Trabalhista encarregado de transcrever cartões de ponto.\n"
            "Gere estritamente linhas no formato CSV com delimitador ponto-e-vírgula (;).\n\n"
            f"CABEÇALHO OBRIGATÓRIO (primeira linha):\n{header_str}\n\n"
            "DIRETRIZES DE FORMATAÇÃO:\n"
            "1. NÃO adicione blocos de markdown (sem ```csv).\n"
            "2. NÃO escreva texto antes ou depois da tabela.\n"
            "3. Cada linha DEVE conter exatamente 13 campos (1 data + 12 batidas de ponto).\n"
            "4. Se o empregado teve menos de 6 turnos, preencha os horários restantes com vazios (;;).\n"
            "5. Para dias sem batidas (DSR, folgas, férias, faltas), coloque a data e os 12 campos vazios.\n"
            "Exemplo com 2 turnos:\n"
            "29/10/2018;08:10;12:15;13:50;20:10;;;;;;;;\n"
            "Exemplo sem batidas:\n"
            "04/11/2018;;;;;;;;;;;;"
        )

        chunks = self._split_text(text_context, max_chars=3500)
        all_dfs: List[pd.DataFrame] = []

        for idx, chunk in enumerate(chunks, 1):
            logger.info(f"Typist: Processando lote {idx}/{len(chunks)}...")
            user_prompt = f"REGISTROS DE PONTO:\n{chunk}\n\nCSV:"

            if exec_mode in ("test", "openrouter"):
                raw_csv = self._infer_openrouter(system_prompt, user_prompt)
            else:
                raw_csv = self._infer_local(system_prompt, user_prompt)

            parsed_df = self._parse_csv_output(raw_csv)
            if not parsed_df.empty:
                all_dfs.append(parsed_df)

        if all_dfs:
            final_df = pd.concat(all_dfs, ignore_index=True)
            final_df = final_df[final_df["Data"].str.strip().str.lower() != "data"]
        else:
            final_df = pd.DataFrame(columns=COLUNAS_CARTAO)

        for col in COLUNAS_CARTAO:
            if col not in final_df.columns:
                final_df[col] = ""
        final_df = final_df[COLUNAS_CARTAO]

        return self._export_dataframes(final_df, csv_path, xlsx_path, output_dir)

    # =========================================================================
    # 3. MÉTODOS AUXILIARES E EXPORTAÇÃO CHRONOLÓGICA INTELIGENTE
    # =========================================================================
    def _ollama_chat(self, **kwargs):
        """Chama o Ollama com 'thinking' desativado quando suportado (família Qwen3)."""
        kwargs.setdefault("think", False)
        try:
            return self.ollama_client.chat(**kwargs)
        except TypeError:
            kwargs.pop("think", None)
            return self.ollama_client.chat(**kwargs)
        except Exception as e:
            if "think" in str(e).lower():
                kwargs.pop("think", None)
                return self.ollama_client.chat(**kwargs)
            raise

    def _infer_local(self, system: str, user: str) -> str:
        try:
            resp = self._ollama_chat(
                model=self.ollama_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                options={
                    "temperature": 0.0,
                    "num_ctx": 4096,
                    "num_predict": 1200
                }
            )
            return resp['message']['content'].strip()
        except Exception as e:
            logger.error(f"Typist local falhou: {e}")
            return ""

    def _infer_openrouter(self, system: str, user: str, max_tokens: int = 1500) -> str:
        if not self.openrouter_api_key:
            logger.error("Typist: OPENROUTER_API_KEY ausente.")
            return ""

        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.openrouter_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            # Modelos de raciocínio queimariam o budget de tokens "pensando"
            "reasoning": {"effort": "none", "exclude": True}
        }
        try:
            r = requests.post(self.openrouter_url, headers=headers, json=payload, timeout=90)
            if r.status_code == 400:
                # Modelo não suporta campos estendidos: retry com payload mínimo
                payload.pop("reasoning", None)
                r = requests.post(self.openrouter_url, headers=headers, json=payload, timeout=90)
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            return (msg.get("content") or "").strip()
        except Exception as e:
            logger.error(f"Typist remoto falhou: {e}")
            return ""

    # =========================================================================
    # DIGITAÇÃO DE FICHA FINANCEIRA (ABA C DO EXCEL)
    # =========================================================================
    def process_ficha_financeira(
        self, 
        text_context: str, 
        process_num: str,
        mode: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extrai rubricas salariais e competências (MMM-YY) a partir das Fichas Financeiras/Holerites.
        Retorna estrutura para montagem da matriz horizontal no Excel.
        """
        exec_mode = mode or os.getenv("EXECUTION_MODE", "production").lower()
        if not text_context.strip():
            logger.warning(f"Typist: Texto de ficha financeira vazio para {process_num}.")
            return {"colunas_verbas": [], "linhas": []}

        system_prompt = (
            "Você é um Perito Contábil especializado em Fichas Financeiras e Folhas de Pagamento.\n"
            "Analise os extratos e extraia os valores mensais de cada rubrica salarial.\n\n"
            "SAÍDA OBRIGATÓRIA EM JSON ESTREITO:\n"
            "{\n"
            '  "colunas_verbas": ["SALARIO BASE", "COMPL. SALARIO", "PREMIO"],\n'
            '  "linhas": [\n'
            '    {"competencia": "May-21", "valores": {"SALARIO BASE": 1500.00, "COMPL. SALARIO": 1185.26, "PREMIO": 57.50}},\n'
            '    {"competencia": "Jun-21", "valores": {"SALARIO BASE": 1500.00, "COMPL. SALARIO": 1345.00, "PREMIO": null}}\n'
            "  ]\n"
            "}\n"
            "REGRAS:\n"
            "- Competência estritamente no padrão MMM-YY (ex: Jan-21, Feb-21, Mar-21, etc).\n"
            "- Apenas números decimais com ponto (sem 'R$'). Use null para rubricas ausentes no mês."
        )

        def _extrair(ctx_limit: int) -> Dict[str, Any]:
            user_prompt = f"EXTRATOS DA FICHA FINANCEIRA:\n{text_context[:ctx_limit]}\n\nJSON:"
            if exec_mode in ("test", "openrouter"):
                raw = self._infer_openrouter(system_prompt, user_prompt, max_tokens=4096)
            else:
                resp = self._ollama_chat(
                    model=self.ollama_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    format="json",
                    options={"temperature": 0.0, "num_ctx": 8192, "num_predict": 4096}
                )
                raw = resp['message']['content'].strip()

            parsed = self._parse_json_resiliente(raw)
            return parsed if isinstance(parsed, dict) else {}

        try:
            data = _extrair(10000)

            # Retry determinístico com contexto reduzido quando o modelo local
            # não conseguiu estruturar nada (contexto longo demais para o modelo)
            if (not data.get("linhas") or not data.get("colunas_verbas")) and len(text_context) > 6000:
                logger.warning("Ficha financeira vazia na 1ª tentativa. Repetindo com contexto reduzido (6k chars)...")
                data = _extrair(6000)

            if not isinstance(data, dict):
                return {"colunas_verbas": [], "linhas": []}
            return data

        except Exception as e:
            logger.error(f"Typist: Falha na extração da ficha financeira: {e}")
            return {"colunas_verbas": [], "linhas": []}

    @staticmethod
    def _parse_json_resiliente(raw: str) -> Dict[str, Any]:
        """Extrai JSON da resposta removendo markdown/think tags e reparando truncamento."""
        if not raw:
            return {}
        clean = re.sub(r'(?i)<think>[\s\S]*?</think>', '', raw)
        clean = re.sub(r'```(?:json)?', '', clean).strip()

        start = clean.find('{')
        end = clean.rfind('}')
        if start == -1:
            return {}

        if end == -1 or end < start:
            # JSON truncado: descarta chave pendurada e retrocede até estrutura válida
            frag = re.sub(r'[,\{]\s*"[^"\\]*"?\s*:?\s*$', '', clean[start:])
            text = frag.rstrip().rstrip(',')
            for _ in range(100):
                candidate = text
                if len(re.findall(r'(?<!\\)"', candidate)) % 2 != 0:
                    candidate += '"'
                stack, in_str = [], False
                for ch in candidate:
                    if ch == '"':
                        in_str = not in_str
                    elif not in_str:
                        if ch in ('{', '['):
                            stack.append(ch)
                        elif ch == '}' and stack and stack[-1] == '{':
                            stack.pop()
                        elif ch == ']' and stack and stack[-1] == '[':
                            stack.pop()
                for opener in reversed(stack):
                    candidate += '}' if opener == '{' else ']'
                candidate = re.sub(r',\s*([\]}])', r'\1', candidate)
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    cut = text.rfind(',')
                    if cut != -1:
                        text = text[:cut]
                        continue
                    cut = max(text.rfind('}'), text.rfind(']'))
                    if cut != -1:
                        text = text[:cut + 1]
                        continue
                    return {}
            return {}
        else:
            clean = clean[start:end + 1]

        clean = re.sub(r',\s*([\]}])', r'\1', clean)
        try:
            return json.loads(clean)
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _parse_csv_output(raw_csv: str) -> pd.DataFrame:
        if not raw_csv:
            return pd.DataFrame(columns=COLUNAS_CARTAO)

        clean = re.sub(r'```(?:csv)?', '', raw_csv).strip()

        try:
            df = pd.read_csv(io.StringIO(clean), sep=';', on_bad_lines='skip', dtype=str)
            if len(df.columns) >= 13:
                df = df.iloc[:, :13]
                df.columns = COLUNAS_CARTAO
                return df
        except Exception:
            pass

        rows = []
        for line in clean.split("\n"):
            line_str = line.strip()
            if not line_str or line_str.lower().startswith("data"):
                continue

            parts = [p.strip() for p in line_str.split(";")]
            if re.match(r'^\d{2}/\d{2}/\d{4}$', parts[0]):
                if len(parts) < 13:
                    parts.extend([""] * (13 - len(parts)))
                rows.append(parts[:13])

        return pd.DataFrame(rows, columns=COLUNAS_CARTAO) if rows else pd.DataFrame(columns=COLUNAS_CARTAO)

    def _export_dataframes(self, df: pd.DataFrame, csv_path: Path, xlsx_path: Path, out_dir: Path) -> List[Path]:
        """
        Deduplicação de alta precisão e ordenação temporal:
        - Se uma mesma data aparecer na transição de duas páginas, prioriza a linha com mais batidas.
        - Ordena rigorosamente de forma cronológica (ex: 2018 até 2025).
        """
        df = df.fillna("")

        # 1. Converte data temporária para ordenação
        df["_dt"] = pd.to_datetime(df["Data"], format="%d/%m/%Y", errors="coerce")
        # Descarta linhas onde a data é inválida
        df = df[df["_dt"].notnull()].copy()

        # 2. Pontuação de preenchimento: dá prioridade para linhas que têm horários preenchidos
        df["_score_batidas"] = 0
        for col in COLUNAS_HORARIOS:
            df["_score_batidas"] += (df[col].str.strip() != "").astype(int)

        # 3. Ordena por Data (crescente) e por score de batidas (decrescente)
        df.sort_values(by=["_dt", "_score_batidas"], ascending=[True, False], inplace=True)

        # 4. Remove duplicatas da mesma data mantendo a que tem mais batidas
        df.drop_duplicates(subset=["Data"], keep="first", inplace=True)

        # 5. Remove colunas auxiliares
        df.drop(columns=["_dt", "_score_batidas"], inplace=True)

        # 6. Exportação final em CSV com ; e Excel
        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False, engine='openpyxl')
        logger.info(
            f"Typist: Planilhas consolidadas com SUCESSO! Total de {len(df)} registros diários "
            f"(de {df['Data'].iloc[0] if not df.empty else 'N/A'} até {df['Data'].iloc[-1] if not df.empty else 'N/A'}) em {out_dir}"
        )
        return [csv_path, xlsx_path]

    @staticmethod
    def _split_text(text: str, max_chars: int = 3500) -> List[str]:
        lines = text.split("\n")
        chunks, curr, cur_len = [], [], 0
        for l in lines:
            if cur_len + len(l) > max_chars and curr:
                chunks.append("\n".join(curr))
                curr, cur_len = [l], len(l)
            else:
                curr.append(l)
                cur_len += len(l)
        if curr:
            chunks.append("\n".join(curr))
        return chunks

    @staticmethod
    def _save_empty_sheets(csv_path: Path, xlsx_path: Path):
        df = pd.DataFrame(columns=COLUNAS_CARTAO)
        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False, engine='openpyxl')