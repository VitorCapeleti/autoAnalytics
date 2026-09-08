import re
import logging
from typing import Dict, Optional
import fitz

logger = logging.getLogger(__name__)


class PreambleHarvester:
    """Extrai deterministamente dados cadastrais do preâmbulo do PJe e da Sentença."""

    CNJ_PATTERN = re.compile(r'\b(\d{7}[-_.]?\d{2}[-_.]?\d{4}[-_.]?\d[-_.]?\d{2}[-_.]?\d{4})\b')
    VARA_PATTERN = re.compile(r'(?i)(?:\d+ª\s+)?VARA\s+DO\s+TRABALHO(?:\s+DE\s+[\w\s\-/]+|\s*-\s*[\w\s\-/]+)')
    TRT_PATTERN = re.compile(r'(?i)TRIBUNAL\s+REGIONAL\s+DO\s+TRABALHO(?:\s+DA\s+\d+ª\s+REGI[AÃ]O)?')
    AUTUACAO_PATTERN = re.compile(r'(?i)(?:distribui[cç][aã]o|autua[cç][aã]o|ajuizamento|data de juntada)[:\s]+(\d{2}/\d{2}/\d{4})')
    
    RECLAMANTE_PATTERN = re.compile(r'(?i)(?:RECLAMANTE|AUTOR(?:A)?|EXEQUENTE)[:\s]+([^\n\r,;]+)')
    RECLAMADA_PATTERN = re.compile(r'(?i)(?:RECLAMAD[AO]|R[EÉ]U|EXECUTAD[AO])[:\s]+([^\n\r,;]+)')

    @classmethod
    def harvest(cls, doc_path: str, sentenca_path: Optional[str] = None) -> Dict[str, str]:
        metadata = {
            "numero_processo": "N/A",
            "vara_trt": "N/A",
            "data_ajuizamento": "N/A",
            "reclamante": "N/A",
            "reclamada": "N/A",
            "relatorio_contratual": ""
        }

        # 1. Varre os primeiros blocos do PDF Master (Autuação / Petição Inicial)
        try:
            doc_master = fitz.open(doc_path)
            header_text = ""
            for i in range(min(3, len(doc_master))):
                header_text += doc_master[i].get_text("text") + "\n"
            doc_master.close()

            cls._extract_fields_from_text(header_text, metadata)
        except Exception as e:
            logger.error(f"Erro ao extrair metadados da capa: {e}")

        # 2. Varre a Sentença (se disponível): extrai cabeçalho judicial e relatório
        if sentenca_path:
            try:
                doc_sentenca = fitz.open(sentenca_path)
                sentenca_header = ""
                # Lê até as duas primeiras páginas da sentença (onde fica o Relatório dos Fatos)
                for i in range(min(2, len(doc_sentenca))):
                    sentenca_header += doc_sentenca[i].get_text("text") + "\n"
                doc_sentenca.close()

                cls._extract_fields_from_text(sentenca_header, metadata)
                metadata["relatorio_contratual"] = sentenca_header[:3500].strip()
            except Exception as e:
                logger.error(f"Erro ao extrair relatório da sentença: {e}")

        return metadata

    @classmethod
    def _extract_fields_from_text(cls, text: str, meta: Dict[str, str]) -> None:
        if meta["numero_processo"] == "N/A":
            m = cls.CNJ_PATTERN.search(text)
            if m:
                meta["numero_processo"] = m.group(1).replace("_", "-")

        if meta["vara_trt"] == "N/A":
            vara = cls.VARA_PATTERN.search(text)
            trt = cls.TRT_PATTERN.search(text)
            vara_str = vara.group(0).strip() if vara else ""
            trt_str = trt.group(0).strip() if trt else ""
            if vara_str or trt_str:
                meta["vara_trt"] = f"{vara_str} / {trt_str}".strip(" /")

        if meta["data_ajuizamento"] == "N/A":
            m = cls.AUTUACAO_PATTERN.search(text)
            if m:
                meta["data_ajuizamento"] = m.group(1)

        if meta["reclamante"] == "N/A":
            m = cls.RECLAMANTE_PATTERN.search(text)
            if m:
                meta["reclamante"] = m.group(1).strip()

        if meta["reclamada"] == "N/A":
            m = cls.RECLAMADA_PATTERN.search(text)
            if m:
                meta["reclamada"] = m.group(1).strip()