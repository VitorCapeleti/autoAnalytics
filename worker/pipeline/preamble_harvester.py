import re
import logging
from typing import Dict, Optional
import fitz

logger = logging.getLogger(__name__)


class PreambleHarvester:
    """Extrai deterministamente dados cadastrais do preâmbulo do PJe e da Sentença."""

    TRT_MAP = {
        "01": "TRT da 1ª Região (RJ)", "02": "TRT da 2ª Região (SP)", "03": "TRT da 3ª Região (MG)",
        "04": "TRT da 4ª Região (RS)", "05": "TRT da 5ª Região (BA)", "06": "TRT da 6ª Região (PE)",
        "07": "TRT da 7ª Região (CE)", "08": "TRT da 8ª Região (PA/AP)", "09": "TRT da 9ª Região (PR)",
        "10": "TRT da 10ª Região (DF/TO)", "11": "TRT da 11ª Região (AM/RR)", "12": "TRT da 12ª Região (SC)",
        "13": "TRT da 13ª Região (PB)", "14": "TRT da 14ª Região (RO/AC)", "15": "TRT da 15ª Região (Campinas/SP)",
        "16": "TRT da 16ª Região (MA)", "17": "TRT da 17ª Região (ES)", "18": "TRT da 18ª Região (GO)",
        "19": "TRT da 19ª Região (AL)", "20": "TRT da 20ª Região (SE)", "21": "TRT da 21ª Região (RN)",
        "22": "TRT da 22ª Região (PI)", "23": "TRT da 23ª Região (MT)", "24": "TRT da 24ª Região (MS)"
    }

    @staticmethod
    def format_cnj(clean_num: str) -> str:
        """Aplica máscara CNJ: NNNNNNN-DD.AAAA.J.TR.OOOO."""
        digits = "".join(re.findall(r'\d+', clean_num))
        if len(digits) == 20:
            return f"{digits[:7]}-{digits[7:9]}.{digits[9:13]}.{digits[13:14]}.{digits[14:16]}.{digits[16:20]}"
        return clean_num

    @classmethod
    def harvest(cls, doc_path: str, process_num: str, sentenca_path: Optional[str] = None) -> Dict[str, str]:
        cnj_formatado = cls.format_cnj(process_num)
        
        # Deriva o TRT matematicamente pelos dígitos 15 e 16 do CNJ
        trt_str = "Justiça do Trabalho"
        clean_digits = "".join(re.findall(r'\d+', process_num))
        if len(clean_digits) == 20 and clean_digits[13] == "5":
            cod_trt = clean_digits[14:16]
            trt_str = cls.TRT_MAP.get(cod_trt, f"TRT da {int(cod_trt)}ª Região")

        meta = {
            "numero_processo": cnj_formatado,
            "vara_trt": trt_str,
            "data_ajuizamento": "N/A",
            "reclamante": "N/A",
            "reclamada": "N/A",
            "relatorio_fatos": ""
        }

        # 1. Varredura da capa oficial do PJe
        try:
            doc = fitz.open(doc_path)
            capa_text = ""
            for i in range(min(2, len(doc))):
                capa_text += doc[i].get_text("text") + "\n"
            doc.close()

            # Captura de Vara / Órgão Julgador
            vara_match = re.search(r'(?i)(?:órgão julgador|juízo|vara|local)[\s:]+([^\n\r,]+vara[^\n\r,]+|(?:\d+ª\s+)?vara\s+do\s+trabalho[^\n\r]+)', capa_text)
            if vara_match:
                meta["vara_trt"] = f"{vara_match.group(1).strip()} / {trt_str}"
            else:
                simples_vara = re.search(r'(?i)((?:\d+ª\s+)?VARA\s+DO\s+TRABALHO[^\n\r]+)', capa_text)
                if simples_vara:
                    meta["vara_trt"] = f"{simples_vara.group(1).strip()} / {trt_str}"

            # Captura de Data de Distribuição / Ajuizamento
            dt_match = re.search(r'(?i)(?:distribui[cç][aã]o|autua[cç][aã]o|ajuizamento|data)[:\s]+(\d{2}/\d{2}/\d{4})', capa_text)
            if dt_match:
                meta["data_ajuizamento"] = dt_match.group(1)

            # Partes (Reclamante e Reclamada)
            rec_m = re.search(r'(?i)(?:AUTOR|RECLAMANTE|EXEQUENTE)[:\s]+([^\n\r,;]{3,80})', capa_text)
            if rec_m:
                meta["reclamante"] = rec_m.group(1).strip()

            reu_m = re.search(r'(?i)(?:R[EÉ]U|RECLAMAD[AO]|EXECUTAD[AO])[:\s]+([^\n\r,;]{3,80})', capa_text)
            if reu_m:
                meta["reclamada"] = reu_m.group(1).strip()

        except Exception as e:
            logger.error(f"PreambleHarvester: Erro na leitura da capa: {e}")

        # 2. Varredura do Relatório da Sentença (Admissão, Demissão e Salário)
        if sentenca_path:
            try:
                doc_sent = fitz.open(sentenca_path)
                relatorio = ""
                # O relatório dos fatos está sempre nas 2 primeiras páginas da sentença
                for i in range(min(2, len(doc_sent))):
                    relatorio += doc_sent[i].get_text("text") + "\n"
                doc_sent.close()
                meta["relatorio_fatos"] = relatorio[:2500].strip()
                # Extração determinística dos dados contratuais (Deterministic-First):
                # garante admissão/demissão/função/salário mesmo se a LLM local
                # for fraca e deixar os campos com o valor padrão
                meta["contrato_extraido"] = cls._extract_contract_fields(relatorio)
            except Exception as e:
                logger.error(f"PreambleHarvester: Erro no relatório da sentença: {e}")

        return meta

    @staticmethod
    def _extract_contract_fields(relatorio: str) -> Dict[str, str]:
        """
        Extrai deterministicamente admissão, demissão, função e salário do
        relatório dos fatos da sentença. Padrões típicos de redação judicial:
        'admitido em 08/02/2021', 'demitido em 05/09/2025', 'função de vendedor',
        'salário de R$ 1.500,00'.
        """
        out: Dict[str, str] = {}
        if not relatorio:
            return out

        m = re.search(
            r'(?i)(?:admitid[ao]|admiss[aã]o)(?:\s+do\s+(?:autor|reclamante))?\s*(?:em|data\s+de)?\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})',
            relatorio
        )
        if m:
            out["data_admissao"] = m.group(1)

        m = re.search(
            r'(?i)(?:demitid[ao]|dispensad[ao]|desligad[ao]|rescis[ãa]o\s+do\s+contrato)(?:\s+do\s+(?:autor|reclamante))?\s*(?:em|data\s+de)?\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})',
            relatorio
        )
        if m:
            out["data_demissao"] = m.group(1)

        m = re.search(
            r'(?i)(?:fun[çc][ãa]o|cargo)\s+(?:de|era|exercia)?\s*[:\-]?\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ /\-]{2,45})',
            relatorio
        )
        if m:
            funcao = m.group(1).strip(" .,;-")
            if len(funcao) >= 3:
                out["funcao"] = funcao

        m = re.search(
            r'(?i)sal[aá]rio(?:\s+(?:mensal|base|contratual))?\s*(?:de|no valor de)?\s*R\$\s*([\d\.]+(?:,\d{2})?|\d+)',
            relatorio
        )
        if m:
            out["remuneracao_base"] = f"R$ {m.group(1)}"

        return out

    @classmethod
    def detect_fase_processual(cls, toc_titles: list[str]) -> str:
        """
        Analisa os últimos atos do sumário (ordem cronológica reversa)
        para determinar a fase processual real do processo no PJe.
        """
        # Varre do ato mais recente para o mais antigo
        titulos_rev = [t.lower().strip() for t in reversed(toc_titles)]

        for t in titulos_rev[:10]:
            # 1. Fase Recursal
            if any(k in t for k in ["acordao", "acórdão"]):
                return "Fase Recursal (Acórdão Proferido no TRT)"
            if any(k in t for k in ["recurso ordinario", "recurso ordinário", "contrarraz"]):
                return "Fase Recursal (Pendente de Julgamento de RO)"
            if any(k in t for k in ["agravo de peticao", "agravo de petição"]):
                return "Execução (Agravo de Petição Pendente)"

            # 2. Liquidação e Cumprimento de Sentença
            if any(k in t for k in ["pericia contabil", "perícia contábil", "laudo pericial"]):
                return "Liquidação de Sentença (Perícia Contábil)"
            if any(k in t for k in ["homologacao de calculos", "homologação de cálculos", "decisao de liquidacao"]):
                return "Execução / Cumprimento de Sentença"
            if any(k in t for k in ["calculos", "cálculos", "impugnacao aos calculos"]):
                return "Liquidação de Sentença"

            # 3. Fase de Conhecimento (1º Grau)
            if any(k in t for k in ["embargos de declaracao", "embargos de declaração"]):
                return "Fase de Conhecimento (Pendente de Sentença de Embargos)"
            if any(k in t for k in ["sentenca", "sentença"]):
                return "Fase de Conhecimento (Sentença Proferida - Não Transitada)"
            if any(k in t for k in ["razoes finais", "razões finais", "audiencia", "audiência"]):
                return "Fase de Conhecimento (Instrução Encerrada)"

        return "Fase de Conhecimento"
