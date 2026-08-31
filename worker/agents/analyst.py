import os
import re
import json
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from openai import OpenAI
from docx import Document
from docx.shared import Pt, RGBColor

logger = logging.getLogger(__name__)

class AnalystAgent:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY")
        )
        self.model = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")
        
    def analyze(self, context: str, process_num: str) -> Dict[str, Any]:
        system_prompt = """
        Você é o Analista de Processos Trabalhistas.
        Responda OBRIGATORIAMENTE apenas com um objeto JSON puro, sem marcações Markdown, sem preâmbulo e sem texto explicativo.
        
        Estrutura obrigatória:
        {
            "classificacao": "procedente" ou "improcedente",
            "admissao": "DD/MM/AAAA ou N/A",
            "demissao": "DD/MM/AAAA ou N/A",
            "ajuizamento": "DD/MM/AAAA ou N/A",
            "verbas_deferidas": ["item 1", "item 2"],
            "analise_decisoes": "texto explicativo",
            "requer_digitacao": true ou false
        }
        """
        
        user_prompt = f"Contexto dos autos do processo {process_num}:\n{context}\n\nRetorne apenas o JSON:"
        
        try:
            response = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=self.model,
                temperature=0.1
            )
            
            # Validação defensiva da resposta da API
            if not response or not hasattr(response, 'choices') or not response.choices:
                logger.error(f"Payload retornado sem 'choices' válidos: {response}")
                return self._fallback_data()

            choice = response.choices[0]
            if not hasattr(choice, 'message') or choice.message is None:
                logger.error(f"Estrutura 'choice.message' inexistente: {choice}")
                return self._fallback_data()

            # Captura de conteúdo com fallback para modelos de reasoning
            raw_content = choice.message.content
            if not raw_content:
                if hasattr(choice.message, 'reasoning_content') and choice.message.reasoning_content:
                    raw_content = choice.message.reasoning_content
                elif hasattr(choice.message, 'reasoning') and choice.message.reasoning:
                    raw_content = choice.message.reasoning

            if not raw_content:
                logger.error(f"LLM retornou resposta em branco ou nula. Payload da mensagem: {choice.message}")
                return self._fallback_data()

            logger.info(f"Resposta bruta da LLM ({len(raw_content)} chars):\n{raw_content}")
            return self._safe_json_parse(raw_content)
            
        except Exception as e:
            logger.error(f"Erro na requisição ou extração da LLM: {e}")
            return self._fallback_data()

    def _safe_json_parse(self, raw_text: Optional[str]) -> Dict[str, Any]:
        """Extrai e valida o JSON com fallback defensivo contra marcações e nulls."""
        if not raw_text:
            return self._fallback_data()

        # Remove blocos markdown ```json ... ```
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)

        data = None
        # 1. Tentativa de parse direto
        try:
            data = json.loads(cleaned)
        except Exception:
            # 2. Busca do primeiro bloco {...} válido via Regex
            match = re.search(r"(\{.*\})", raw_text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(1))
                except Exception:
                    pass

        if not isinstance(data, dict):
            logger.warning("Falha ao desserializar JSON da LLM. Aplicando fallback seguro.")
            return self._fallback_data()

        # Normalização de campos para evitar 'NoneType'
        return {
            "classificacao": data.get("classificacao") or "N/A",
            "admissao": data.get("admissao") or "N/A",
            "demissao": data.get("demissao") or "N/A",
            "ajuizamento": data.get("ajuizamento") or "N/A",
            "verbas_deferidas": data.get("verbas_deferidas") if isinstance(data.get("verbas_deferidas"), list) else [],
            "analise_decisoes": data.get("analise_decisoes") or "Nenhuma análise detalhada retornada.",
            "requer_digitacao": bool(data.get("requer_digitacao", False))
        }

    def _fallback_data(self) -> Dict[str, Any]:
        return {
            "classificacao": "ERRO_ANALISE",
            "admissao": "N/A",
            "demissao": "N/A",
            "ajuizamento": "N/A",
            "verbas_deferidas": [],
            "analise_decisoes": "Não foi possível extrair os parâmetros automaticamente da decisão judicial.",
            "requer_digitacao": False
        }

    def generate_report(self, analysis_data: Dict[str, Any], process_num: str, output_dir: Path) -> Path:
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