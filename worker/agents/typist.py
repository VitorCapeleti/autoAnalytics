import os
import io
import re
import logging
import pandas as pd
from typing import List, Optional
from pathlib import Path
from openai import OpenAI

logger = logging.getLogger(__name__)

class TypistAgent:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            timeout=90.0,
            default_headers={
                "HTTP-Referer": "https://github.com/lexcalc",
                "X-Title": "LexCalc Pipeline"
            }
        )
        self.model = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")

    def process_tabular_data(self, text_context: str, process_num: str, output_dir: Path) -> List[Path]:
        system_prompt = (
            "Você é um extrator de dados tabulares puramente mecânico (conversor de texto jurídico para CSV). "
            "Sua única saída permitida é o conteúdo CSV delimitado por ponto e vírgula (;). "
            "PROIBIÇÕES ABSOLUTAS:\n"
            "1. NÃO gere rascunho de algoritmo ou notas explicativas (em inglês ou português).\n"
            "2. NÃO use markdown (não use ```csv ou ```).\n"
            "3. A primeira linha da resposta DEVE ser OBRIGATORIAMENTE o cabeçalho: Data;Entrada1;Saida1;Entrada2;Saida2;TotalHoras;Observacao\n"
            "4. Se o texto não contiver registros legíveis de ponto, retorne apenas a linha do cabeçalho."
        )

        user_prompt = f"""Converta os registros de ponto e cartões de ponto do texto abaixo estritamente no padrão tabular CSV.

TEXTO BRUTO DOS AUTOS ({process_num}):
---
{text_context}
---

EXEMPLO DE SAÍDA EXIGIDA:
Data;Entrada1;Saida1;Entrada2;Saida2;TotalHoras;Observacao
01/10/2020;08:00;12:00;13:00;17:00;08:00;Normal
02/10/2020;08:00;12:00;13:00;19:30;10:30;Hora Extra
03/10/2020;;;;;;Folga / DSR
04/10/2020;;;;;;Férias

REGRAS DE CONVERSÃO:
- Use sempre o formato de data DD/MM/AAAA.
- Mantenha exatamente 6 pontos e vírgula por linha para manter as 7 colunas alinhadas.
- Horários não registrados ou ausentes devem ficar em branco entre os delimitadores (ex: ';;;;;;Folga').
- NÃO ESCREVA NENHUMA FRASE ANTES OU DEPOIS DA TABELA.

Comece imediatamente com a linha do cabeçalho:
Data;Entrada1;Saida1;Entrada2;Saida2;TotalHoras;Observacao"""

        raw_content = ""
        try:
            response = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=self.model,
                temperature=0.1,
                max_tokens=3500
            )

            if response and hasattr(response, 'choices') and response.choices:
                choice = response.choices[0]
                if hasattr(choice, 'message') and choice.message:
                    raw_content = choice.message.content or ""
                    
                    if not raw_content:
                        if hasattr(choice.message, 'reasoning_content') and choice.message.reasoning_content:
                            raw_content = choice.message.reasoning_content
                        elif hasattr(choice.message, 'reasoning') and choice.message.reasoning:
                            raw_content = choice.message.reasoning

            logger.info(f"Typist: Resposta bruta da LLM recebida ({len(raw_content)} chars).")

        except Exception as e:
            logger.error(f"Typist: Falha na requisição da LLM: {e}")

        # Higienização e parsing do CSV
        df = self._safe_csv_parse(raw_content)

        csv_path = output_dir / f"Planilha_{process_num}.csv"
        xlsx_path = output_dir / f"Planilha_{process_num}.xlsx"

        try:
            df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
            df.to_excel(xlsx_path, index=False, engine='openpyxl')
            logger.info(f"Typist: Planilhas geradas com sucesso ({len(df)} registros válidos exportados).")
        except Exception as e:
            logger.error(f"Typist: Erro na gravação dos arquivos de planilha: {e}")

        return [csv_path, xlsx_path]

    def _safe_csv_parse(self, raw_text: Optional[str]) -> pd.DataFrame:
        default_columns = ["Data", "Entrada1", "Saida1", "Entrada2", "Saida2", "TotalHoras", "Observacao"]

        if not raw_text or not raw_text.strip():
            logger.warning("Typist: Conteúdo retornado vazio. Gerando planilha limpa.")
            return pd.DataFrame(columns=default_columns)

        # 1. Remove formatações Markdown
        cleaned = re.sub(r"^```(?:csv)?\s*", "", raw_text.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)

        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]

        # 2. Localiza onde a tabela realmente começa (ignora o pensamento em inglês prévio)
        header_index = -1
        for idx, line in enumerate(lines):
            normalized = line.lower().replace(" ", "")
            if "data;entrada1;saida1" in normalized:
                header_index = idx
                break

        if header_index == -1:
            logger.warning("Typist: Cabeçalho não encontrado no texto da LLM. Aplicando fallback seguro.")
            return pd.DataFrame(columns=default_columns)

        # 3. Mantém apenas a partir do cabeçalho e filtra linhas de dados que contenham o delimitador
        table_lines = [lines[header_index]]
        date_pattern = re.compile(r"^\d{2}[/-]\d{2}[/-]\d{2,4}")

        for line in lines[header_index + 1:]:
            # Descarta linhas que não possuem ';' ou que sejam frases soltas em inglês
            if ';' not in line:
                continue
            
            parts = line.split(';')
            first_col = parts[0].strip()
            
            # Valida se a primeira coluna é uma data plausível ou número de dia
            if date_pattern.match(first_col) or first_col.isdigit():
                table_lines.append(line)

        csv_payload = "\n".join(table_lines)

        try:
            df = pd.read_csv(io.StringIO(csv_payload), sep=';', on_bad_lines='skip', dtype=str)
            df.dropna(how='all', inplace=True)
            return df
        except Exception as e:
            logger.warning(f"Typist: Erro no parser do pandas ({e}). Retornando estrutura base.")
            return pd.DataFrame(columns=default_columns)