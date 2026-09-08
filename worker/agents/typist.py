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


class TypistAgent:
    def __init__(self):
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3-lexcalc")
        self.ollama_client = ollama.Client(host=self.ollama_host)

        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", os.getenv("AI_API_KEY", ""))
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", os.getenv("AI_MODEL_NAME", "meta-llama/llama-3.3-70b-instruct:free"))
        self.openrouter_url = "https://openrouter.ai/api/v1/chat/completions"

    # =========================================================================
    # FAST-PATH DETERMINÍSTICO (ZERO VRAM, ZERO TOKENS)
    # =========================================================================
    @staticmethod
    def _try_deterministic_parse(text: str) -> List[Dict[str, str]]:
        """
        Varre o texto em stream de tokens: localiza datas e captura todos os
        horários existentes entre uma data e a subsequente (suporta layouts multilinhas).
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
            # Limita a janela até a próxima data ou 350 caracteres à frente
            end_pos = date_matches[i + 1].start() if i + 1 < total_dates else min(start_pos + 350, len(text))
            
            window_text = text[start_pos:end_pos]
            times = time_pattern.findall(window_text)

            # Classificação de status operacional
            obs = "Normal"
            upper_window = window_text.upper()
            for marker in ["DSR", "FOLGA", "FALTA", "FERIADO", "ATESTADO", "COMPENSADO", "COMPENSACAO", "FERIAS"]:
                if marker in upper_window:
                    obs = marker.capitalize()
                    break

            e1 = times[0] if len(times) > 0 else ""
            s1 = times[1] if len(times) > 1 else ""
            e2 = times[2] if len(times) > 2 else ""
            s2 = times[3] if len(times) > 3 else ""
            tot = times[4] if len(times) > 4 else ""

            # Se houver apenas 1 horário e status for DSR/Folga/Falta, atribui a total/obs
            if len(times) == 1 and obs != "Normal":
                e1, tot = "", times[0]

            registros.append({
                "Data": current_date,
                "Entrada1": e1,
                "Saida1": s1,
                "Entrada2": e2,
                "Saida2": s2,
                "TotalHoras": tot,
                "Observacao": obs
            })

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
            logger.warning(f"Typist: Sem dados tabulares para {process_num}.")
            self._save_empty_sheets(csv_path, xlsx_path)
            return [csv_path, xlsx_path]

        # 1. Executa Fast-Path
        fast_records = self._try_deterministic_parse(text_context)
        
        # VALIDAÇÃO CRÍTICA DE QUALIDADE:
        # Apenas aceita se pelo menos 35% dos registros possuírem batidas preenchidas ou afastamentos formais
        valid_punches = sum(
            1 for r in fast_records 
            if (r["Entrada1"] and r["Saida1"]) or r["Observacao"] in ["Dsr", "Folga", "Falta", "Férias", "Atestado", "Compensado"]
        )
        density = (valid_punches / len(fast_records)) if fast_records else 0.0

        if len(fast_records) >= 15 and density >= 0.35:
            logger.info(f"Typist Fast-Path VÁLIDO: {len(fast_records)} dias extraídos ({valid_punches} com batidas/afastamentos). Zero LLM.")
            df = pd.DataFrame(fast_records)
            return self._export_dataframes(df, csv_path, xlsx_path, output_dir)

        # 2. Fallback obrigatório para LLM (Micro-Lotes CSV) caso o Fast-Path falhe na densidade
        logger.warning(
            f"Typist Fast-Path INSUFICIENTE (Densidade: {density:.1%}). "
            f"Acionando LLM em Micro-Lotes para garantir a integridade dos dados..."
        )
        
        chunks = self._split_text(text_context, max_chars=3000)
        all_dfs = []

        system_prompt = (
            "Você é um Digitador Pericial Trabalhista.\n"
            "Extraia o espelho de ponto em formato CSV estrito delimitado por ponto-e-vírgula (;).\n"
            "COLUNAS OBRIGATÓRIAS:\n"
            "Data;Entrada1;Saida1;Entrada2;Saida2;TotalHoras;Observacao\n\n"
            "REGRAS:\n"
            "- Não inclua marcação markdown (sem ```csv).\n"
            "- Capture rigorosamente as batidas de entrada e saída.\n"
            "- Exemplo: 01/08/2023;08:00;12:00;13:00;17:00;08:00;Normal"
        )

        for idx, chunk in enumerate(chunks, 1):
            logger.info(f"Typist: Inferindo lote {idx}/{len(chunks)} via LLM...")
            user_prompt = f"Cartões de ponto:\n{chunk}\n\nCSV:"
            
            if exec_mode in ("test", "openrouter"):
                raw_csv = self._infer_openrouter(system_prompt, user_prompt)
            else:
                raw_csv = self._infer_local(system_prompt, user_prompt)

            parsed_df = self._parse_csv_output(raw_csv)
            if not parsed_df.empty:
                all_dfs.append(parsed_df)

        if all_dfs:
            final_df = pd.concat(all_dfs, ignore_index=True)
            final_df = final_df[final_df["Data"] != "Data"]
            final_df.drop_duplicates(subset=["Data", "Entrada1", "Saida1"], inplace=True)
        else:
            final_df = pd.DataFrame(columns=["Data", "Entrada1", "Saida1", "Entrada2", "Saida2", "TotalHoras", "Observacao"])

        return self._export_dataframes(final_df, csv_path, xlsx_path, output_dir)

    def _infer_local(self, system: str, user: str) -> str:
        try:
            # Sem format JSON schema! Texto puro via streaming acelerado na RTX 3060
            resp = self.ollama_client.chat(
                model=self.ollama_model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                options={
                    "temperature": 0.0,
                    "num_ctx": 4096,
                    "num_predict": 1024
                }
            )
            return resp['message']['content'].strip()
        except Exception as e:
            logger.error(f"Typist local falhou: {e}")
            return ""

    def _infer_openrouter(self, system: str, user: str) -> str:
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
        """Converte o retorno de texto puro do modelo em DataFrame estruturado."""
        if not raw_csv:
            return pd.DataFrame()

        # Limpeza de markdown caso o modelo tenha incluído
        clean = re.sub(r'```(?:csv)?', '', raw_csv).strip()
        expected_cols = ["Data", "Entrada1", "Saida1", "Entrada2", "Saida2", "TotalHoras", "Observacao"]

        try:
            df = pd.read_csv(io.StringIO(clean), sep=';', on_bad_lines='skip', dtype=str)
            # Normaliza colunas
            if len(df.columns) >= 7:
                df = df.iloc[:, :7]
                df.columns = expected_cols
                return df
        except Exception:
            pass

        # Fallback de parsing linha a linha se o delimitador falhou
        rows = []
        for line in clean.split("\n"):
            parts = [p.strip() for p in line.split(";")]
            if len(parts) >= 6 and re.match(r'\d{2}/\d{2}/\d{4}', parts[0]):
                while len(parts) < 7:
                    parts.append("")
                rows.append(parts[:7])

        return pd.DataFrame(rows, columns=expected_cols) if rows else pd.DataFrame()

    def _export_dataframes(self, df: pd.DataFrame, csv_path: Path, xlsx_path: Path, out_dir: Path) -> List[Path]:
        try:
            df["_dt"] = pd.to_datetime(df["Data"], format="%d/%m/%Y", errors="coerce")
            df.sort_values(by="_dt", inplace=True)
            df.drop(columns=["_dt"], inplace=True)
        except Exception:
            pass

        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False, engine='openpyxl')
        logger.info(f"Typist: Planilhas consolidadas ({len(df)} registros) em {out_dir}")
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
        df = pd.DataFrame(columns=["Data", "Entrada1", "Saida1", "Entrada2", "Saida2", "TotalHoras", "Observacao"])
        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False, engine='openpyxl')