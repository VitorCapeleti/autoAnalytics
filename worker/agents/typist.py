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
    # FAST-PATH DETERMINÍSTICO (ZERO GPU)
    # =========================================================================
    @staticmethod
    def _try_deterministic_parse(text: str) -> List[Dict[str, str]]:
        """
        Rastreia sequencialmente datas (DD/MM/AAAA) e aloca até 12 horários (HH:MM)
        para cada registro nas colunas Entrada1..Saída6.
        """
        date_pattern = re.compile(r'\b(\d{2}/\d{2}/\d{4})\b')
        time_pattern = re.compile(r'\b([012]?\d:[0-5]\d)\b')

        date_matches = list(date_pattern.finditer(text))
        if not date_matches:
            return []

        registros = []
        total_dates = len(date_matches)

        for i in range(total_dates):
            current_date = date_matches[i].group(1)
            start_pos = date_matches[i].end()
            # Delimita a janela até a próxima data ou 400 caracteres à frente
            end_pos = date_matches[i + 1].start() if i + 1 < total_dates else min(start_pos + 400, len(text))

            window_text = text[start_pos:end_pos]
            times = time_pattern.findall(window_text)

            # Normaliza horários para o formato HH:MM com 2 dígitos na hora
            formatted_times = []
            for t in times:
                parts = t.split(":")
                formatted_times.append(f"{int(parts[0]):02d}:{parts[1]}")

            # Inicializa a linha com a data e as 12 colunas vazias
            row_dict: Dict[str, str] = {"Data": current_date}
            for idx, col in enumerate(COLUNAS_HORARIOS):
                row_dict[col] = formatted_times[idx] if idx < len(formatted_times) else ""

            registros.append(row_dict)

        return registros

    # =========================================================================
    # MOTOR PRINCIPAL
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

        # 1. Tentativa via Fast-Path Determinístico (<10ms)
        fast_records = self._try_deterministic_parse(text_context)
        
        # Valida se há horários preenchidos no fast-path
        valid_punches = sum(1 for r in fast_records if r["Entrada1"] != "")
        density = (valid_punches / len(fast_records)) if fast_records else 0.0

        if len(fast_records) >= 15 and density >= 0.30:
            logger.info(
                f"Typist Fast-Path VÁLIDO: {len(fast_records)} dias mapeados "
                f"({valid_punches} com batidas detectadas). Processamento instantâneo."
            )
            df = pd.DataFrame(fast_records)[COLUNAS_CARTAO]
            return self._export_dataframes(df, csv_path, xlsx_path, output_dir)

        # 2. Fallback para LLM (Micro-Lotes CSV) se o layout do PDF for irregular
        logger.warning(
            f"Typist Fast-Path insuficiente (Densidade de batidas: {density:.1%}). "
            "Acionando inferência em micro-lotes estruturados..."
        )

        header_str = ";".join(COLUNAS_CARTAO)
        system_prompt = (
            "Você é um Digitador Pericial Trabalhista encarregado de transcrever cartões de ponto.\n"
            "Gere estritamente linhas no formato CSV com delimitador ponto-e-vírgula (;).\n\n"
            f"CABEÇALHO OBRIGATÓRIO (primeira linha):\n{header_str}\n\n"
            "DIRETRIZES DE FORMATAÇÃO:\n"
            "1. NÃO adicione blocos de markdown (sem ```csv ou ```).\n"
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
            # Remove eventuais cabeçalhos repetidos pela LLM entre lotes
            final_df = final_df[final_df["Data"].str.strip().str.lower() != "data"]
            final_df.drop_duplicates(subset=["Data", "Entrada1", "Saída1"], inplace=True)
        else:
            final_df = pd.DataFrame(columns=COLUNAS_CARTAO)

        # Garante a ordem e completude das 13 colunas
        for col in COLUNAS_CARTAO:
            if col not in final_df.columns:
                final_df[col] = ""
        final_df = final_df[COLUNAS_CARTAO]

        return self._export_dataframes(final_df, csv_path, xlsx_path, output_dir)

    def _infer_local(self, system: str, user: str) -> str:
        try:
            resp = self.ollama_client.chat(
                model=self.ollama_model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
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

    def _infer_openrouter(self, system: str, user: str) -> str:
        if not self.openrouter_api_key:
            logger.error("Typist: OPENROUTER_API_KEY ausente.")
            return ""

        headers = {"Authorization": f"Bearer {self.openrouter_api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.openrouter_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.0,
            "max_tokens": 1500
        }
        try:
            r = requests.post(self.openrouter_url, headers=headers, json=payload, timeout=90)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"Typist remoto falhou: {e}")
            return ""

    @staticmethod
    def _parse_csv_output(raw_csv: str) -> pd.DataFrame:
        """Parseia o texto CSV e padroniza rigorosamente as 13 colunas."""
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
        """Ordena cronologicamente e exporta o CSV com ponto-e-vírgula e o arquivo Excel."""
        df = df.fillna("")
        try:
            df["_dt"] = pd.to_datetime(df["Data"], format="%d/%m/%Y", errors="coerce")
            df.sort_values(by="_dt", inplace=True)
            df.drop(columns=["_dt"], inplace=True)
        except Exception:
            pass
        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False, engine='openpyxl')
        logger.info(f"Typist: Planilhas geradas com {len(df)} linhas padronizadas em {out_dir}")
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