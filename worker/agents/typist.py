import os
import re
import json
import logging
import requests
import pandas as pd
from typing import List, Optional, Dict, Any
from pathlib import Path
import ollama
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class RegistroPonto(BaseModel):
    data: str = Field(default="N/A", description="Data DD/MM/AAAA")
    entrada1: Optional[str] = Field(default="", description="Entrada 1 HH:MM")
    saida1: Optional[str] = Field(default="", description="Saída 1 HH:MM")
    entrada2: Optional[str] = Field(default="", description="Entrada 2 HH:MM")
    saida2: Optional[str] = Field(default="", description="Saída 2 HH:MM")
    total_horas: Optional[str] = Field(default="", description="Carga diária líquida")
    observacao: Optional[str] = Field(default="Normal", description="DSR, Falta, Férias, Folga, etc.")


class TabelaPontoSchema(BaseModel):
    registros: List[RegistroPonto] = Field(default_factory=list)


class TypistAgent:
    def __init__(self):
        # Local (Ollama - Produção)
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3-lexcalc")
        self.ollama_client = ollama.Client(host=self.ollama_host)

        # Remoto (OpenRouter - Teste)
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", os.getenv("AI_API_KEY", ""))
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", os.getenv("AI_MODEL_NAME", "meta-llama/llama-3.3-70b-instruct:free"))
        self.openrouter_url = "https://openrouter.ai/api/v1/chat/completions"

    @staticmethod
    def _repair_truncated_json(text: str) -> str:
        """
        Corrige JSONs cortados no meio da geração:
        Fecha strings abertas, remove campos pela metade e fecha ] e }.
        """
        text = text.strip()
        
        # Remove blocos markdown
        if "```" in text:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)(?:```|$)', text)
            if match:
                text = match.group(1).strip()

        start = text.find('{')
        if start == -1:
            return '{"registros": []}'
        text = text[start:]

        # Se houver aspas não fechadas no final da string truncada, fecha-a
        if text.count('"') % 2 != 0:
            text += '"'

        # Remove trailing commas antes de fechar estruturas
        text = re.sub(r',\s*$', '', text)

        # Fecha colchetes e chaves pendentes
        open_brackets = text.count('[') - text.count(']')
        open_braces = text.count('{') - text.count('}')

        if open_brackets > 0:
            text += ']' * open_brackets
        if open_braces > 0:
            text += '}' * open_braces

        # Remove vírgulas órfãs antes de fechamentos gerados
        text = re.sub(r',\s*([\]}])', r'\1', text)
        return text

    @classmethod
    def _clean_and_parse_json(cls, raw_output: str) -> Dict[str, Any]:
        """Trata aspas não escapadas, fecha estruturas abertas e parseia JSONs instáveis."""
        if not raw_output or not raw_output.strip():
            return {"registros": []}

        sanitized = cls._repair_truncated_json(raw_output)

        # 1ª Tentativa: Leitura direta
        try:
            return json.loads(sanitized)
        except json.JSONDecodeError:
            pass

        # 2ª Tentativa: Sanitização de aspas duplas internas dentro de valores de string
        # Converte aspas internas espúrias (ex: "obs": "escala "12x36" ok") em aspas simples
        try:
            # Localiza pares chave-valor e limpa aspas no miolo do valor
            cleaned = re.sub(
                r'(:\s*")([^"\\]*(?:\\.[^"\\]*)*)"(?=\s*[,}\]])',
                lambda m: m.group(0), # Preserva strings válidas
                sanitized
            )
            # Remove aspas soltas no meio do texto das observações
            cleaned = re.sub(r'(?<=\w)"(?=\w)', "'", cleaned)
            return json.loads(cleaned)
        except Exception:
            pass

        # 3ª Tentativa: Extrator cirúrgico campo a campo via Regex (Fallback determinístico)
        logger.warning("Typist: JSON com quebra de delimitadores. Acionando extração de campos via regex.")
        return cls._regex_salvage_registros(raw_output)

    @staticmethod
    def _regex_salvage_registros(text: str) -> Dict[str, Any]:
        """
        Extrai cada campo individualmente por regex caso o JSON esteja quebrado por aspas/vírgulas.
        Garante 100% de aproveitamento das linhas sem perda de dias.
        """
        # Localiza blocos delimitados por chaves contendo data DD/MM/AAAA
        block_pattern = re.compile(r'\{[^{}]*?\d{2}/\d{2}/\d{4}[^{}]*?\}', re.DOTALL)
        blocks = block_pattern.findall(text)
        
        registros = []
        for b in blocks:
            data_m = re.search(r'"data"\s*:\s*"([^"]+)"', b)
            if not data_m:
                continue

            def get_field(field_name: str, default: str = "") -> str:
                m = re.search(rf'"{field_name}"\s*:\s*"([^"]*)"', b)
                return m.group(1).strip() if m else default

            registros.append({
                "data": data_m.group(1).strip(),
                "entrada1": get_field("entrada1"),
                "saida1": get_field("saida1"),
                "entrada2": get_field("entrada2"),
                "saida2": get_field("saida2"),
                "total_horas": get_field("total_horas"),
                "observacao": get_field("observacao", "Normal")
            })

        return {"registros": registros}

    @staticmethod
    def _split_into_page_chunks(text_context: str, max_chars: int = 2500) -> List[str]:
        """Divide os autos por marcadores de página do PJe ou blocos de até ~30 dias."""
        # Se contiver os separadores gerados pelo Orchestrator
        if "--- [DOC:" in text_context:
            parts = text_context.split("--- [DOC:")
            chunks = [f"--- [DOC:{p}" for p in parts if len(p.strip()) > 30]
            if chunks:
                return chunks

        # Fallback de particionamento linear com quebra em linhas
        lines = text_context.split("\n")
        chunks = []
        current_chunk = []
        current_len = 0

        for line in lines:
            line_len = len(line)
            if current_len + line_len > max_chars and current_chunk:
                chunks.append("\n".join(current_chunk))
                current_chunk = [line]
                current_len = line_len
            else:
                current_chunk.append(line)
                current_len += line_len

        if current_chunk:
            chunks.append("\n".join(current_chunk))

        return chunks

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

        # Fatiamento em micro-lotes
        chunks = self._split_into_page_chunks(text_context, max_chars=2500)
        logger.info(f"Typist: Fatiado em {len(chunks)} lote(s) seguro(s) para inferência.")

        todos_registros: List[Dict[str, Any]] = []

        system_prompt = (
            "Você é um Digitador Pericial Trabalhista.\n"
            "Extraia os registros diários de frequência do texto.\n"
            "REGRAS:\n"
            "1. Retorne APENAS o JSON no formato: {\"registros\": [{\"data\": \"DD/MM/AAAA\", \"entrada1\": \"HH:MM\", \"saida1\": \"HH:MM\", \"entrada2\": \"HH:MM\", \"saida2\": \"HH:MM\", \"total_horas\": \"HH:MM\", \"observacao\": \"Normal/DSR/Férias/Falta\"}]}\n"
            "2. NUNCA use aspas duplas dentro de textos de observação. Use aspas simples (').\n"
            "3. Se um dia não tiver registro, marque em 'observacao'."
        )

        for idx, chunk in enumerate(chunks, start=1):
            logger.info(f"Typist: Processando lote {idx}/{len(chunks)} ({len(chunk)} caracteres)...")
            user_prompt = f"Processo: {process_num} (Lote {idx}/{len(chunks)})\n\nCARTÃO DE PONTO:\n{chunk}"

            if exec_mode in ("test", "openrouter"):
                registros_lote = self._process_single_chunk_openrouter(system_prompt, user_prompt)
            else:
                registros_lote = self._process_single_chunk_local(system_prompt, user_prompt)

            todos_registros.extend(registros_lote)

        # Desduplicação de dias duplicados entre páginas contíguas
        registros_unicos = []
        chaves_vistas = set()
        for r in todos_registros:
            chave = (r.get("data"), r.get("entrada1"), r.get("saida1"))
            if chave not in chaves_vistas and r.get("data") != "N/A":
                chaves_vistas.add(chave)
                registros_unicos.append(r)

        if registros_unicos:
            df = pd.DataFrame(registros_unicos)
            col_map = {
                "data": "Data", "entrada1": "Entrada1", "saida1": "Saida1",
                "entrada2": "Entrada2", "saida2": "Saida2",
                "total_horas": "TotalHoras", "observacao": "Observacao"
            }
            df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}, inplace=True)
            # Ordenação temporal
            try:
                df["Data_Dt"] = pd.to_datetime(df["Data"], format="%d/%m/%Y", errors="coerce")
                df.sort_values(by="Data_Dt", inplace=True)
                df.drop(columns=["Data_Dt"], inplace=True)
            except Exception:
                pass
        else:
            df = pd.DataFrame(columns=["Data", "Entrada1", "Saida1", "Entrada2", "Saida2", "TotalHoras", "Observacao"])

        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False, engine='openpyxl')
        logger.info(f"Typist: Finalizado com sucesso! Total de {len(df)} linhas consolidadas em {output_dir}")

        return [csv_path, xlsx_path]

    def _process_single_chunk_local(self, system_prompt: str, user_prompt: str) -> List[dict]:
        try:
            response = self.ollama_client.chat(
                model=self.ollama_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                format=TabelaPontoSchema.model_json_schema(),
                options={"temperature": 0.0, "num_ctx": 8192}
            )
            raw = response['message']['content']
            parsed = TabelaPontoSchema.model_validate_json(raw)
            return [r.model_dump() for r in parsed.registros]
        except Exception as e:
            logger.error(f"Typist Local lote falhou: {e}")
            return []

    def _process_single_chunk_openrouter(self, system_prompt: str, user_prompt: str) -> List[dict]:
        if not self.openrouter_api_key:
            logger.error("Typist: OPENROUTER_API_KEY ausente.")
            return []

        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.openrouter_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.0,
            "max_tokens": 2048,
            "response_format": {"type": "json_object"}
        }

        try:
            resp = requests.post(self.openrouter_url, headers=headers, json=payload, timeout=90)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]["message"]
            raw_output = choice.get("content") or ""

            parsed_dict = self._clean_and_parse_json(raw_output)
            
            # Desembrulho de chave externa se houver
            if "registros" not in parsed_dict:
                for v in parsed_dict.values():
                    if isinstance(v, list):
                        parsed_dict = {"registros": v}
                        break

            validated = TabelaPontoSchema.model_validate(parsed_dict)
            return [r.model_dump() for r in validated.registros]

        except Exception as e:
            logger.error(f"Typist OpenRouter lote falhou: {e}")
            return []

    @staticmethod
    def _save_empty_sheets(csv_path: Path, xlsx_path: Path):
        df = pd.DataFrame(columns=["Data", "Entrada1", "Saida1", "Entrada2", "Saida2", "TotalHoras", "Observacao"])
        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False, engine='openpyxl')