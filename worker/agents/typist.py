import os
import logging
import pandas as pd
from typing import List, Optional
from pathlib import Path
import ollama
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class RegistroPonto(BaseModel):
    data: str = Field(description="Data no formato DD/MM/AAAA")
    entrada1: Optional[str] = Field(default="", description="Primeiro horário de entrada HH:MM")
    saida1: Optional[str] = Field(default="", description="Primeiro horário de saída HH:MM")
    entrada2: Optional[str] = Field(default="", description="Segundo horário de entrada HH:MM")
    saida2: Optional[str] = Field(default="", description="Segundo horário de saída HH:MM")
    total_horas: Optional[str] = Field(default="", description="Total de horas trabalhadas")
    observacao: Optional[str] = Field(default="Normal", description="Folga, DSR, Férias, Falta, etc.")

class TabelaPontoSchema(BaseModel):
    registros: List[RegistroPonto]

class TypistAgent:
    def __init__(self):
        self.host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.model = os.getenv("OLLAMA_MODEL", "qwen3-lexcalc")
        self.client = ollama.Client(host=self.host)

    def process_tabular_data(self, text_context: str, process_num: str, output_dir: Path) -> List[Path]:
        logger.info(f"Typist: Extraindo dados tabulares localmente ({len(text_context)} caracteres)...")
        
        system_prompt = (
            "Você é um Digitador e Extrator Contábil. Extraia os registros de frequência e cartões de ponto dos autos."
            "Sua única saída permitida é o conteúdo CSV delimitado por ponto e vírgula (;)."
        )
        
        user_prompt = f"Texto dos autos ({process_num}):\n\n{text_context}"
        
        registros_dict = []
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                format=TabelaPontoSchema.model_json_schema(),
                options={
                    "temperature": 0.0,
                    "num_ctx": 8192
                }
            )
            
            parsed = TabelaPontoSchema.model_validate_json(response['message']['content'])
            registros_dict = [r.model_dump() for r in parsed.registros]
            logger.info(f"Typist: {len(registros_dict)} registros tabulares capturados via JSON Schema.")
            
        except Exception as e:
            logger.error(f"Typist: Falha na extração de dados tabulares: {e}")

        if registros_dict:
            df = pd.DataFrame(registros_dict)
            df.rename(columns={
                "data": "Data", "entrada1": "Entrada1", "saida1": "Saida1",
                "entrada2": "Entrada2", "saida2": "Saida2",
                "total_horas": "TotalHoras", "observacao": "Observacao"
            }, inplace=True)
        else:
            df = pd.DataFrame(columns=["Data", "Entrada1", "Saida1", "Entrada2", "Saida2", "TotalHoras", "Observacao"])

        csv_path = output_dir / f"Planilha_{process_num}.csv"
        xlsx_path = output_dir / f"Planilha_{process_num}.xlsx"

        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False, engine='openpyxl')

        return [csv_path, xlsx_path]