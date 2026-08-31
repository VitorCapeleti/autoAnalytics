import fitz
import logging
import re
from typing import List, Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class PdfSegmenter:
    def __init__(self, target_keywords: Optional[List[str]] = None):
        self.target_keywords = target_keywords or [
            "sentença", "acórdão", "petição inicial",
            "contestação", "laudo", "cartão de ponto",
            "ficha financeira", "cálculo", "termo de audiência"
        ]
        # Expressão regular otimizada para busca rápida
        self.keyword_pattern = re.compile(
            r'\b(' + '|'.join(self.target_keywords) + r')\b', 
            re.IGNORECASE
        )

    def segment_by_toc(self, file_path: Path, output_dir: Path) -> List[Dict[str, str]]:
        doc = fitz.open(str(file_path))
        toc = doc.get_toc()
        total_pages = len(doc)
        
        if not toc:
            logger.warning(f"TOC ausente em {file_path}. Acionando fallback geométrico.")
            segments = self._fallback_geometric_segmentation(doc, output_dir)
            doc.close()
            return segments
            
        segmented_files = []
        pages_retained = 0  # Tracker de páginas mantidas
        
        for i, item in enumerate(toc):
            level, title, start_page = item
            if not self._is_target_document(title):
                continue
                
            end_page = toc[i+1][2] - 1 if i + 1 < len(toc) else total_pages
            if start_page > end_page: 
                end_page = total_pages
                
            output_file = self._generate_output_path(output_dir, title, start_page, end_page)
            self._extract_pages(doc, max(0, start_page - 1), end_page - 1, output_file)
            
            retained = (end_page - start_page) + 1
            pages_retained += retained
            
            segmented_files.append({
                "title": title, 
                "path": str(output_file),
                "pages": retained
            })
            
        # Log de Validação de Otimização
        reduction = 100 - ((pages_retained / total_pages) * 100) if total_pages > 0 else 0
        logger.info(f"Otimização PDF: Original={total_pages} pgs | Extraído={pages_retained} pgs | Redução={reduction:.2f}%")
        
        doc.close()
        return segmented_files

    def _fallback_geometric_segmentation(self, doc: fitz.Document, output_dir: Path) -> List[Dict[str, str]]:
        markers = []
        total_pages = len(doc)

        for page_num in range(total_pages):
            page = doc[page_num]
            # Extrai blocos: (x0, y0, x1, y1, "texto", block_no, block_type)
            blocks = page.get_text("blocks")
            
            # Analisa apenas os 5 primeiros blocos
            for b in blocks[:5]:
                if b[-1] != 0:  # Ignora imagens (block_type != 0)
                    continue
                
                y0, text = b[1], b[4].strip()
                
                # Otimização: Ignora blocos no terço inferior da página
                if y0 > (page.rect.height / 3):
                    continue
                
                match = self.keyword_pattern.search(text)
                if match and len(text) < 150: # Evita falsos positivos em blocos densos
                    markers.append({
                        "title": match.group(1).lower(),
                        "start_page": page_num + 1
                    })
                    break # Encontrou o marcador da página, avança para próxima página

        if not markers:
            logger.warning("Fallback geométrico não encontrou peças alvo.")
            return []

        # Consolidação dos intervalos
        segmented_files = []
        for i, marker in enumerate(markers):
            start = marker["start_page"]
            end = markers[i+1]["start_page"] - 1 if i + 1 < len(markers) else total_pages
            
            if start > end:
                continue

            output_file = self._generate_output_path(output_dir, marker["title"], start, end)
            self._extract_pages(doc, max(0, start - 1), end - 1, output_file)
            segmented_files.append({"title": marker["title"], "path": str(output_file)})

        return segmented_files

    def _is_target_document(self, title: str) -> bool:
        return bool(self.keyword_pattern.search(title))
        
    def _generate_output_path(self, output_dir: Path, title: str, start: int, end: int) -> Path:
        safe_title = "".join(c if c.isalnum() else "_" for c in title).strip("_").lower()
        return output_dir / f"{safe_title}_{start}_{end}.pdf"

    def _extract_pages(self, doc: fitz.Document, start: int, end: int, output_path: Path) -> None:
        new_doc = fitz.open()
        new_doc.insert_pdf(doc, from_page=start, to_page=end)
        new_doc.save(str(output_path), garbage=3, deflate=True) # Compressão máxima do artefato
        new_doc.close()