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
            "Você é o Analista de Processos Trabalhistas, e serve como extrator de dados jurídicos.
            Responda OBRIGATORIAMENTE apenas com um objeto JSON puro, sem marcações Markdown, sem preâmbulo e sem texto explicativo."
            "Sua única saída permitida é um objeto JSON válido:
            {
                "classificacao": "procedente" ou "improcedente",
                "admissao": "DD/MM/AAAA ou N/A",
                "demissao": "DD/MM/AAAA ou N/A",
                "ajuizamento": "DD/MM/AAAA ou N/A",
                "verbas_deferidas": ["item 1", "item 2"],
                "analise_decisoes": "texto explicativo",
                "requer_digitacao": true ou false
            }"
            "É TERMINANTEMENTE PROIBIDO notas, introduções ou explicações em inglês ou português. "
            "Comece a resposta imediatamente com o caractere '{' e encerre com '}' para o JSON."
        """
        
        user_prompt = f"""Analise os trechos dos autos do processo trabalhista abaixo e extraia os dados conforme o modelo.

TEXTO DO PROCESSO ({process_num}):
---
{context}
---

EXEMPLO DE SAÍDA EXIGIDA:
{{
  "classificacao": "parcialmente procedente",
  "admissao": "07/11/2018",
  "demissao": "15/06/2021",
  "ajuizamento": "N/A",
  "verbas_deferidas": [
    "Horas extras e reflexos",
    "Intervalo intrajornada",
    "Repouso semanal remunerado em dobro"
  ],
  "analise_decisoes": "Julgado parcialmente procedente para deferir horas extras excedentes e RSR em dobro com base na SDI-1 410 do TST. Indeferido pedido de PLR proporcional.",
  "requer_digitacao": true
}}

INSTRUÇÃO FINAL: Não escreva nada além do JSON. Se uma data não for conclusiva, use "N/A". Se o processo for improcedente, "verbas_deferidas" deve ser [].
Gere o JSON iniciando imediatamente com {{:"""

        try:
            response = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=self.model,
                temperature=0.1,
                max_tokens=2500
            )
            
            if not response or not hasattr(response, 'choices') or not response.choices:
                logger.error("API retornou resposta vazia.")
                return self._fallback_data()

            choice = response.choices[0]
            raw_content = choice.message.content or ""

            return self._safe_json_parse(raw_content)
            
        except Exception as e:
            logger.error(f"Falha na chamada da LLM: {e}")
            return self._fallback_data()

    def _safe_json_parse(self, raw_text: Optional[str]) -> Dict[str, Any]:
        if not raw_text:
            return self._fallback_data()

        # 1. Limpeza de eventuais blocos Markdown
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)

        data = None
        
        # 2. Parse direto
        try:
            data = json.loads(cleaned)
        except Exception:
            # 3. Extração via Regex buscando o primeiro objeto JSON completo
            match = re.search(r"(\{[\s\S]*\})", raw_text)
            if match:
                try:
                    data = json.loads(match.group(1))
                except Exception:
                    pass

        if not isinstance(data, dict):
            logger.error(
                f"\n{'='*30} PAYLOAD BRUTO DA LLM (FALHA NO PARSE) {'='*30}\n"
                f"{raw_text[:2000]}\n"
                f"{'='*86}"
            )
            return self._fallback_data()

        # 4. Sanitização e desduplicação das verbas
        raw_verbas = data.get("verbas_deferidas", [])
        sanitized_verbas = []
        if isinstance(raw_verbas, list):
            seen = set()
            for v in raw_verbas:
                v_str = str(v).strip()
                if v_str and v_str not in seen:
                    sanitized_verbas.append(v_str)
                    seen.add(v_str)
        elif isinstance(raw_verbas, str) and raw_verbas.strip():
            sanitized_verbas = [raw_verbas.strip()]

        return {
            "classificacao": str(data.get("classificacao", "N/A")),
            "admissao": str(data.get("admissao", "N/A")),
            "demissao": str(data.get("demissao", "N/A")),
            "ajuizamento": str(data.get("ajuizamento", "N/A")),
            "verbas_deferidas": sanitized_verbas,
            "analise_decisoes": str(data.get("analise_decisoes", "Nenhuma análise detalhada fornecida.")),
            "requer_digitacao": bool(data.get("requer_digitacao", len(sanitized_verbas) > 0))
        }

    def _fallback_data(self) -> Dict[str, Any]:
        return {
            "classificacao": "ERRO_ANALISE",
            "admissao": "N/A",
            "demissao": "N/A",
            "ajuizamento": "N/A",
            "verbas_deferidas": [],
            "analise_decisoes": "Não foi possível estruturar as informações automaticamente.",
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