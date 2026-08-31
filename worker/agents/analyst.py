import os
import json
import logging
from pathlib import Path
from sambanova import SambaNova
from docx import Document
from docx.shared import Pt, RGBColor

logger = logging.getLogger(__name__)

class AnalystAgent:
    def __init__(self):
        self.client = SambaNova(
            api_key=os.getenv("SAMBANOVA_API_KEY"),
            base_url="https://api.sambanova.ai/v1"
        )
        self.model = os.getenv("SAMBANOVA_MODEL", "Meta-Llama-3.3-70B-Instruct")
        
    def analyze(self, context: str, process_num: str) -> dict:
        system_prompt = """
        Você é o Analista de Processos Trabalhistas. Analise o contexto e retorne EXATAMENTE um JSON válido com a seguinte estrutura:
        {
            "classificacao": "procedente" ou "improcedente",
            "admissao": "DD/MM/AAAA ou N/A",
            "demissao": "DD/MM/AAAA ou N/A",
            "ajuizamento": "DD/MM/AAAA ou N/A",
            "verbas_deferidas": ["lista de verbas", ...],
            "analise_decisoes": "resumo detalhado da sentença e parâmetros",
            "requer_digitacao": true ou false
        }
        """
        
        user_prompt = f"Contexto dos autos do processo {process_num}:\n{context}\n\nExecute a análise e retorne apenas o JSON solicitado."
        
        response = self.client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model=self.model,
            response_format={"type": "json_object"},
            temperature=0.1,
            top_p=0.1
        )
        
        return json.loads(response.choices[0].message.content)

    def generate_report(self, analysis_data: dict, process_num: str, output_dir: Path) -> Path:
        # Mantém a mesma implementação do python-docx atual
        doc = Document()
        
        h1 = doc.styles['Heading 1']
        h1.font.name = 'Calibri'
        h1.font.size = Pt(16)
        h1.font.color.rgb = RGBColor(0, 51, 102)

        doc.add_heading(f'RESUMO DE ANÁLISE — {process_num}', level=1)
        doc.add_paragraph(f"Classificação: {analysis_data.get('classificacao', '').upper()}")
        doc.add_paragraph(f"Admissão: {analysis_data.get('admissao', 'N/A')}")
        doc.add_paragraph(f"Demissão: {analysis_data.get('demissao', 'N/A')}")
        doc.add_paragraph(f"Ajuizamento: {analysis_data.get('ajuizamento', 'N/A')}")
        
        doc.add_heading('Verbas Deferidas / Parâmetros', level=2)
        for verba in analysis_data.get('verbas_deferidas', []):
            doc.add_paragraph(verba, style='List Bullet')
            
        doc.add_heading('Análise das Decisões (Dispositivo)', level=2)
        doc.add_paragraph(analysis_data.get('analise_decisoes', ''))

        output_path = output_dir / f"Resumo_{process_num}.docx"
        doc.save(str(output_path))
        return output_path