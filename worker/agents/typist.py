import os
import io
import logging
import pandas as pd
from pathlib import Path
from sambanova import SambaNova

logger = logging.getLogger(__name__)

class TypistAgent:
    def __init__(self):
        self.client = SambaNova(
            api_key=os.getenv("SAMBANOVA_API_KEY"),
            base_url="https://api.sambanova.ai/v1"
        )
        self.model = os.getenv("SAMBANOVA_MODEL", "Meta-Llama-3.3-70B-Instruct")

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
            temperature=0.0,
            top_p=0.1
        )
        
        csv_content = response.choices[0].message.content.strip()
        csv_content = csv_content.replace('```csv', '').replace('```', '').strip()
        
        df = pd.read_csv(io.StringIO(csv_content), sep=';')
        
        csv_path = output_dir / f"Planilha_{process_num}.csv"
        xlsx_path = output_dir / f"Planilha_{process_num}.xlsx"
        
        df.to_csv(csv_path, index=False, sep=';', encoding='utf-8-sig')
        df.to_excel(xlsx_path, index=False)
        
        return [csv_path, xlsx_path]