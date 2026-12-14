import fitz
import logging
import re
import unicodedata
from enum import Enum
from pathlib import Path
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class DocumentCategory(str, Enum):
    DECISORIO = "decisorio"        # Sentença, Acórdão, Decisões -> RAG
    CONTRATUAL = "contratual"      # Petição, Contestação, TRCT, Holerites, Fichas -> RAG
    TABULAR = "tabular"            # Apenas Espelhos e Cartões de Ponto -> TypistAgent
    IGNORAR = "ignorar"


class PdfSegmenter:
    # Mapeamento léxico normalizado (sem acentos)
    LEXICON_MAP = {
        DocumentCategory.DECISORIO: [
            "sentenca", "acordao", "decisao", "embargos de declaracao",
            "certidao de julgamento", "despacho", "dispositivo", "termo de audiencia"
        ],
        DocumentCategory.CONTRATUAL: [
            "peticao inicial", "contestacao", "contrato de trabalho", "ctps",
            # Dados financeiros/salariais indexados no RAG para o Analista:
            "aditamento", "ficha de registro", "registro de empregado", "livro de registro",
            "trct", "termo de rescisao", "ficha financeira", "fichas financeiras",
            "ficha de pagamento", "historico salarial", "historico de remuneracao",
            "evolucao salarial", "folha de pagamento", "folha salarial", "holerite",
            "holerites", "contracheque", "contracheques", "recibo de pagamento",
            "demonstrativo de pagamento", "comprovante de pagamento", "extrato do fgts"
        ],
        DocumentCategory.TABULAR: [
            "cartao de ponto", "cartoes de ponto", "espelho de ponto", 
            "espelho de jornada", "registro de ponto", "registro de jornada", 
            "controle de ponto", "controle de jornada", "folha de ponto", 
            "folha ponto", "ponto eletronico", "rep", "relatorio de ponto", 
            "relatorio de jornada", "anexo de ponto"
        ]
    }

    # Padrões regex para metadados das margens do PJe
    PJE_ID_PATTERN = re.compile(r'(?:ID\.?|Id\.?|Identificador:?)\s*([a-fA-F0-9]{7,40})', re.IGNORECASE)
    PJE_DATE_PATTERN = re.compile(r'\b(\d{2}/\d{2}/\d{4}(?:\s+\d{2}:\d{2}(?::\d{2})?)?)\b')

    def __init__(self):
        self._compiled_lexicon: Dict[DocumentCategory, re.Pattern] = {
            category: re.compile(
                r'\b(' + '|'.join(map(re.escape, terms)) + r')\b', 
                re.IGNORECASE
            )
            for category, terms in self.LEXICON_MAP.items()
        }

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Remove acentuação e normaliza espaços."""
        nfkd = unicodedata.normalize('NFKD', text)
        return "".join([c for c in nfkd if not unicodedata.combining(c)]).strip()

    def _categorize(self, title: str) -> DocumentCategory:
        norm_title = self._normalize_text(title)
        for category, pattern in self._compiled_lexicon.items():
            if pattern.search(norm_title):
                return category
        return DocumentCategory.IGNORAR

    def _extract_page_pje_metadata(self, doc: fitz.Document, page_num: int) -> Dict[str, Optional[str]]:
        """Extrai ID do PJe e data de juntada dos cabeçalhos/rodapés da página."""
        page = doc[page_num]
        rect = page.rect
        
        # Margens superior e inferior (onde o PJe insere assinaturas eletrônicas)
        header_rect = fitz.Rect(0, 0, rect.width, rect.height * 0.12)
        footer_rect = fitz.Rect(0, rect.height * 0.88, rect.width, rect.height)
        
        marginal_text = page.get_text("text", clip=header_rect) + "\n" + page.get_text("text", clip=footer_rect)
        
        pje_id_match = self.PJE_ID_PATTERN.search(marginal_text)
        pje_date_match = self.PJE_DATE_PATTERN.search(marginal_text)

        return {
            "pje_id": pje_id_match.group(1) if pje_id_match else None,
            "data_juntada": pje_date_match.group(1) if pje_date_match else None
        }

    def segment_by_toc(self, file_path: Path, output_dir: Path) -> List[Dict[str, Any]]:
        """Segmenta o arquivo PJe segregando peças decisórias, contratuais e tabulares."""
        output_dir.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(str(file_path))
        toc = doc.get_toc(simple=False)  # Retorna [lvl, title, page, dest]
        total_pages = len(doc)

        if not toc:
            logger.warning(f"TOC ausente em {file_path}. Acionando fallback geométrico.")
            segments = self._fallback_geometric_segmentation(doc, output_dir)
            doc.close()
            return segments

        segmented_items: List[Dict[str, Any]] = []

        # Determina o intervalo real de páginas respeitando os níveis do TOC
        for i, item in enumerate(toc):
            lvl, title, start_page = item[0], item[1], item[2]
            category = self._categorize(title)
            
            if category == DocumentCategory.IGNORAR:
                continue

            # Busca o próximo marcador de mesmo nível ou nível superior para fechar o corte
            end_page = total_pages
            for next_item in toc[i + 1:]:
                next_lvl, _, next_page = next_item[0], next_item[1], next_item[2]
                if next_lvl <= lvl:
                    end_page = next_page - 1
                    break

            start_page_idx = max(0, start_page - 1)
            end_page_idx = min(total_pages - 1, end_page - 1)

            if start_page_idx > end_page_idx:
                end_page_idx = start_page_idx

            metadata = self._extract_page_pje_metadata(doc, start_page_idx)
            
            # Se o TOC contiver o ID no próprio título, utiliza-o como fallback primário
            title_id_match = self.PJE_ID_PATTERN.search(title)
            if title_id_match:
                metadata["pje_id"] = title_id_match.group(1)

            output_file = self._generate_output_path(output_dir, title, category, start_page, end_page)
            self._extract_pages(doc, start_page_idx, end_page_idx, output_file)

            segmented_items.append({
                "title": title.strip(),
                "category": category.value,
                "path": str(output_file),
                "fls_inicio": start_page,
                "fls_fim": end_page,
                "paginas": (end_page - start_page) + 1,
                "pje_id": metadata["pje_id"] or "NÃO_LOCALIZADO",
                "data": metadata["data_juntada"] or "NÃO_LOCALIZADA"
            })

        doc.close()
        logger.info(f"Segmentação concluída: {len(segmented_items)} peças classificadas extraídas.")
        return segmented_items

    def _fallback_geometric_segmentation(self, doc: fitz.Document, output_dir: Path) -> List[Dict[str, Any]]:
        """Fallback caso o PJe não possua sumário digital."""
        markers = []
        total_pages = len(doc)

        for page_num in range(total_pages):
            page = doc[page_num]
            # Lê o primeiro quarto superior da página procurando cabeçalhos
            blocks = page.get_text("blocks")
            for b in blocks[:4]:
                if b[-1] != 0:
                    continue
                y0, text = b[1], b[4].strip()
                if y0 > (page.rect.height * 0.25):
                    continue

                category = self._categorize(text)
                if category != DocumentCategory.IGNORAR and len(text) < 120:
                    metadata = self._extract_page_pje_metadata(doc, page_num)
                    markers.append({
                        "title": text.split("\n")[0].strip(),
                        "category": category,
                        "start_page": page_num + 1,
                        "metadata": metadata
                    })
                    break

        segmented_items = []
        for i, marker in enumerate(markers):
            start = marker["start_page"]
            end = markers[i + 1]["start_page"] - 1 if i + 1 < len(markers) else total_pages
            if start > end:
                continue

            output_file = self._generate_output_path(
                output_dir, marker["title"], marker["category"], start, end
            )
            self._extract_pages(doc, start - 1, end - 1, output_file)
            
            segmented_items.append({
                "title": marker["title"],
                "category": marker["category"].value,
                "path": str(output_file),
                "fls_inicio": start,
                "fls_fim": end,
                "paginas": (end - start) + 1,
                "pje_id": marker["metadata"]["pje_id"] or "NÃO_LOCALIZADO",
                "data": marker["metadata"]["data_juntada"] or "NÃO_LOCALIZADA"
            })

        return segmented_items

    def _generate_output_path(self, output_dir: Path, title: str, category: DocumentCategory, start: int, end: int) -> Path:
        safe_title = re.sub(r'[^a-zA-Z0-9]', '_', self._normalize_text(title))[:30].strip('_').lower()
        return output_dir / f"{category.value}_{safe_title}_fls{start}_{end}.pdf"

    def _extract_pages(self, doc: fitz.Document, start_idx: int, end_idx: int, output_path: Path) -> None:
        new_doc = fitz.open()
        new_doc.insert_pdf(doc, from_page=start_idx, to_page=end_idx)
        new_doc.save(str(output_path), garbage=3, deflate=True)
        new_doc.close()

    def extract_preamble_metadata(self, doc: fitz.Document) -> str:
        """Extrai texto dos cabeçalhos da Petição Inicial e da Sentença para garantir metadados cadastrais."""
        preamble_chunks = []
        
        # Lê as duas primeiras páginas dos autos (Capa / Petição Inicial)
        for page_idx in range(min(2, len(doc))):
            page_text = doc[page_idx].get_text("text").strip()
            if page_text:
                preamble_chunks.append(f"--- [METADADOS CADASTRAIS - PÁGINA {page_idx + 1}] ---\n{page_text[:1500]}")

        return "\n\n".join(preamble_chunks)