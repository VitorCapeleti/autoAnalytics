import os
import io
import logging
import pandas as pd
from pathlib import Path
from openai import OpenAI

logger = logging.getLogger(__name__)

class TypistAgent:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY")
        )
        self.model = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")

    def process_tabular_data(self, text_context: str, process_num: str, output_dir: Path) -> list[Path]:
        system_prompt = """
        Você é um Digitador estrito. Extraia os dados de ponto/financeiros do texto fornecido.
        Retorne APENAS um formato CSV válido (separado por ponto e vírgula).
        Colunas obrigatórias para Ponto: Data;Entrada1;Saida1;Entrada2;Saida2
        Não adicione texto explicativo ou blocos de markdown.
        """
        
        user_prompt = f"Texto de origem para extração tabular:\n{text_context}"
        
        response = self.client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model=self.model,
            temperature=0.0
        )
        
        csv_content = response.choices[0].message.content.strip()
        csv_content = csv_content.replace('```csv', '').replace('```', '').strip()
        
        df = pd.read_csv(io.StringIO(csv_content), sep=';')
        
        csv_path = output_dir / f"Planilha_{process_num}.csv"
        xlsx_path = output_dir / f"Planilha_{process_num}.xlsx"
        
        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False)
        
        return [csv_path, xlsx_path]