import os
import logging
from typing import List, Optional
from pathlib import Path
import ollama
from pydantic import BaseModel, Field
from docx import Document
from docx.shared import Pt, RGBColor

logger = logging.getLogger(__name__)

class AnaliseSchema(BaseModel):
    classificacao: str = Field(description="'procedente', 'improcedente' ou 'parcialmente procedente'")
    admissao: str = Field(description="Data de admissão DD/MM/AAAA ou N/A")
    demissao: str = Field(description="Data de demissão DD/MM/AAAA ou N/A")
    ajuizamento: str = Field(description="Data de ajuizamento DD/MM/AAAA ou N/A")
    verbas_deferidas: List[str] = Field(description="Lista de verbas deferidas na condenação")
    analise_decisoes: str = Field(description="Resumo do dispositivo da sentença e parâmetros")
    requer_digitacao: bool = Field(description="True se houver condenação em horas extras, cartões de ponto ou verbas financeiras")

class AnalystAgent:
    def __init__(self):
        self.host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        self.model = os.getenv("OLLAMA_MODEL", "qwen3-lexcalc")
        self.client = ollama.Client(host=self.host)
        
    def analyze(self, context: str, process_num: str) -> dict:
        system_prompt = (
            "Você é um Extrator Jurídico Especializado em Direito do Trabalho Brasileiro."
            "Extraia rigorosamente as informações dos autos de acordo com o esquema solicitado."
            "Responda OBRIGATORIAMENTE apenas com um objeto JSON puro, sem marcações Markdown, sem preâmbulo e sem texto explicativo."
        )
        
        user_prompt = f"Processo {process_num}:\n\nContexto dos autos:\n{context}"
        
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                format=AnaliseSchema.model_json_schema(),
                options={
                    "temperature": 0.0,
                    "num_ctx": 8192
                }
            )
            
            raw_json = response['message']['content']
            parsed_data = AnaliseSchema.model_validate_json(raw_json)
            return parsed_data.model_dump()
            
        except Exception as e:
            logger.error(f"Erro na inferência local do Ollama: {e}", exc_info=True)
            return self._fallback_data()

    def _fallback_data(self) -> dict:
        return {
            "classificacao": "ERRO_ANALISE",
            "admissao": "N/A",
            "demissao": "N/A",
            "ajuizamento": "N/A",
            "verbas_deferidas": [],
            "analise_decisoes": "Não foi possível extrair os parâmetros automaticamente da decisão judicial.",
            "requer_digitacao": False
        }

    def generate_report(self, analysis_data: dict, process_num: str, output_dir: Path) -> Path:
        doc = Document()
        
        h1 = doc.styles['Heading 1']
        h1.font.name = 'Calibri'
        h1.font.size = Pt(16)
        h1.font.color.rgb = RGBColor(0, 51, 102)

        doc.add_heading(f'RESUMO DE ANÁLISE — {process_num}', level=1)
        doc.add_paragraph(f"Classificação: {str(analysis_data.get('classificacao')).upper()}")
        doc.add_paragraph(f"Admissão: {analysis_data.get('admissao')}")
        doc.add_paragraph(f"Demissão: {analysis_data.get('demissao')}")
        doc.add_paragraph(f"Ajuizamento: {analysis_data.get('ajuizamento')}")
        
        doc.add_heading('Verbas Deferidas / Parâmetros', level=2)
        verbas = analysis_data.get('verbas_deferidas') or []
        if verbas:
            for verba in verbas:
                doc.add_paragraph(str(verba), style='List Bullet')
        else:
            doc.add_paragraph("Nenhuma verba identificada ou processo improcedente.")
            
        doc.add_heading('Análise das Decisões (Dispositivo)', level=2)
        doc.add_paragraph(str(analysis_data.get('analise_decisoes')))

        output_path = output_dir / f"Resumo_{process_num}.docx"
        doc.save(str(output_path))
        return output_path