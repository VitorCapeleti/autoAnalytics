import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from typing import Dict, Any, List
from pathlib import Path

# Paleta Corporativa Sóbria (Inspirada no PJe-Calc / Modelos)
HEADER_FILL = PatternFill(start_color="9E2928", end_color="9E2928", fill_type="solid")
SUBHEADER_FILL = PatternFill(start_color="F3DEDC", end_color="F3DEDC", fill_type="solid")
LIGHT_FILL = PatternFill(start_color="FBF1F0", end_color="FBF1F0", fill_type="solid")
GRAY_FILL = PatternFill(start_color="E0E0E0", end_color="E0E0E0", fill_type="solid")

FONT_HEADER = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
FONT_TITLE = Font(name="Calibri", size=13, bold=True, color="9E2928")
FONT_SUBTITLE = Font(name="Calibri", size=11, bold=True, color="9E2928")
FONT_BOLD = Font(name="Calibri", size=10, bold=True, color="000000")
FONT_REGULAR = Font(name="Calibri", size=10, color="000000")

BORDER_THIN = Border(
    left=Side(style='thin', color='D9D9D9'),
    right=Side(style='thin', color='D9D9D9'),
    top=Side(style='thin', color='D9D9D9'),
    bottom=Side(style='thin', color='D9D9D9')
)
BORDER_HEADER = Border(
    left=Side(style='medium', color='9E2928'),
    right=Side(style='medium', color='9E2928'),
    top=Side(style='medium', color='9E2928'),
    bottom=Side(style='medium', color='9E2928')
)


class ExcelReportBuilder:
    """Construtor e formatador das planilhas de liquidação em Excel (.xlsx)."""

    @classmethod
    def build_initial_summary(cls, data: Dict[str, Any], output_path: Path) -> Path:
        wb = openpyxl.Workbook()
        
        # =====================================================================
        # ABA 1: Informações Iniciais
        # =====================================================================
        ws_info = wb.active
        ws_info.title = "Informações Iniciais"
        ws_info.views.sheetView[0].showGridLines = True

        ident = data.get("identificacao", {})
        contrato = data.get("contrato", {})
        encargos = data.get("atualizacao_encargos", {})
        verbas_def = data.get("verbas_deferidas", [])

        # Título Master
        ws_info.merge_cells("A1:F1")
        c1 = ws_info["A1"]
        c1.value = f"PARÂMETROS PARA LIQUIDAÇÃO – PJe-CALC – {ident.get('numero_processo', '')}"
        c1.font = Font(name="Calibri", size=13, bold=True, color="9E2928")
        c1.alignment = Alignment(horizontal="center", vertical="center")

        # 1. Dados do Processo
        ws_info["A3"] = "1. DADOS DO PROCESSO"
        ws_info["A3"].font = FONT_TITLE
        
        dados_cadastrais = [
            ("Processo", ident.get("numero_processo", "-")),
            ("Reclamante", ident.get("reclamante", "-")),
            ("Reclamada", ident.get("reclamada", "-")),
            ("Vara / TRT", ident.get("vara_trt", "-")),
            ("Admissão", contrato.get("data_admissao", "-")),
            ("Desligamento", contrato.get("data_demissao", "-")),
            ("Função", contrato.get("funcao", "-")),
            ("Ajuizamento", ident.get("data_ajuizamento", "-")),
            ("Trânsito em julgado", ident.get("data_transito_julgado", "Pendente / Fase Recursal"))
        ]

        curr_r = 4
        for rotulo, valor in dados_cadastrais:
            ws_info.cell(row=curr_r, column=2, value=rotulo).font = FONT_BOLD
            ws_info.cell(row=curr_r, column=2).fill = SUBHEADER_FILL
            ws_info.cell(row=curr_r, column=2).border = BORDER_THIN
            
            c_val = ws_info.cell(row=curr_r, column=3, value=valor)
            c_val.font = FONT_REGULAR
            c_val.border = BORDER_THIN
            ws_info.merge_cells(start_row=curr_r, start_column=3, end_row=curr_r, end_column=6)
            curr_r += 1

        curr_r += 1
        # 2. Documentos Utilizados
        ws_info.cell(row=curr_r, column=1, value="2. DOCUMENTOS UTILIZADOS").font = FONT_TITLE
        curr_r += 1
        
        ws_info.cell(row=curr_r, column=1, value="Documento").font = FONT_HEADER
        ws_info.cell(row=curr_r, column=1).fill = HEADER_FILL
        ws_info.cell(row=curr_r, column=2, value="ID / Folhas").font = FONT_HEADER
        ws_info.cell(row=curr_r, column=2).fill = HEADER_FILL
        ws_info.cell(row=curr_r, column=3, value="Informação Extraída").font = FONT_HEADER
        ws_info.cell(row=curr_r, column=3).fill = HEADER_FILL
        ws_info.merge_cells(start_row=curr_r, start_column=3, end_row=curr_r, end_column=6)
        curr_r += 1

        docs = data.get("documentos_utilizados", [])
        if docs:
            for d in docs:
                ws_info.cell(row=curr_r, column=1, value=d.get("documento", "-")).font = FONT_REGULAR
                ws_info.cell(row=curr_r, column=1).border = BORDER_THIN
                ws_info.cell(row=curr_r, column=2, value=d.get("id_fls", "-")).font = FONT_REGULAR
                ws_info.cell(row=curr_r, column=2).border = BORDER_THIN
                c_inf = ws_info.cell(row=curr_r, column=3, value=d.get("informacao_extraida", "-"))
                c_inf.font = FONT_REGULAR
                c_inf.border = BORDER_THIN
                ws_info.merge_cells(start_row=curr_r, start_column=3, end_row=curr_r, end_column=6)
                curr_r += 1

        curr_r += 1
        # 3. Verbas Deferidas / Parciais (Dinâmico para qualquer processo)
        titulo_secao_3 = "3. CONDENAÇÃO DE MÉRITO (VERBAS DEFERIDAS / PROCEDÊNCIA PARCIAL)"
        ws_info.merge_cells(start_row=curr_r, start_column=1, end_row=curr_r, end_column=6)
        c_s3 = ws_info.cell(row=curr_r, column=1, value=titulo_secao_3)
        c_s3.font = FONT_SUBTITLE
        c_s3.fill = SUBHEADER_FILL
        c_s3.border = BORDER_HEADER
        curr_r += 1

        if verbas_def:
            for vb in verbas_def:
                ws_info.merge_cells(start_row=curr_r, start_column=1, end_row=curr_r, end_column=6)
                resumo_verba = f"• {vb.get('nome_verba', '')} ({vb.get('tipo_procedencia', 'Deferida')}): {vb.get('comando_decisao', '')}"
                c_vb = ws_info.cell(row=curr_r, column=1, value=resumo_verba)
                c_vb.font = FONT_REGULAR
                c_vb.alignment = Alignment(wrap_text=True)
                curr_r += 1
        else:
            ws_info.merge_cells(start_row=curr_r, start_column=1, end_row=curr_r, end_column=6)
            ws_info.cell(row=curr_r, column=1, value="Nenhuma verba condenatória deferida.").font = FONT_REGULAR
            curr_r += 1

        curr_r += 1
        # 4, 5 e 6: Honorários, Custas e Atualização
        # (chaves alinhadas ao CriteriosAtualizacaoEncargos do schema Pydantic)
        texto_atualizacao = (
            f"Correção Monetária e Juros: {encargos.get('juros_correcao_monetaria', 'ADC 58 STF')} | "
            f"Termo Inicial: {encargos.get('termo_inicial_marco', 'Ajuizamento')} | "
            f"FGTS: {encargos.get('fgts_juros', 'N/A')} | "
            f"INSS Reclamante: {encargos.get('inss_cota_reclamante', 'Súmula 368 TST')} | "
            f"INSS Reclamada: {encargos.get('inss_cota_reclamada', 'Encargos patronais')} | "
            f"IRRF: {encargos.get('irrf', 'RRA')}"
        )
        secoes_legais = [
            ("4. HONORÁRIOS ADVOCATÍCIOS DE SUCUMBÊNCIA", encargos.get("honorarios_sucumbenciais", "Conforme decisão judicial")),
            ("5. CUSTAS PROCESSUAIS", encargos.get("custas_processuais", "A cargo da reclamada")),
            ("6. PARÂMETROS GERAIS DE ATUALIZAÇÃO E ENCARGOS", texto_atualizacao)
        ]

        for tit, conteudo in secoes_legais:
            ws_info.merge_cells(start_row=curr_r, start_column=1, end_row=curr_r, end_column=6)
            c_tit = ws_info.cell(row=curr_r, column=1, value=tit)
            c_tit.font = FONT_SUBTITLE
            c_tit.fill = SUBHEADER_FILL
            c_tit.border = BORDER_HEADER
            curr_r += 1

            ws_info.merge_cells(start_row=curr_r, start_column=1, end_row=curr_r, end_column=6)
            c_cnt = ws_info.cell(row=curr_r, column=1, value=str(conteudo))
            c_cnt.font = FONT_REGULAR
            c_cnt.alignment = Alignment(wrap_text=True, vertical="top")
            c_cnt.border = BORDER_THIN
            curr_r += 2

        # 7. Verbas Não Integrantes
        ws_info.merge_cells(start_row=curr_r, start_column=1, end_row=curr_r, end_column=6)
        c_vni_tit = ws_info.cell(row=curr_r, column=1, value="7. VERBAS NÃO INTEGRANTES DO TÍTULO (INDEFERIDAS / EXTINTAS)")
        c_vni_tit.font = FONT_SUBTITLE
        c_vni_tit.fill = GRAY_FILL
        curr_r += 1

        verbas_nao = data.get("verbas_nao_integrantes", [])
        if verbas_nao:
            for v_item in verbas_nao:
                ws_info.merge_cells(start_row=curr_r, start_column=1, end_row=curr_r, end_column=6)
                txt = f"• {v_item.get('verba', '')}: {v_item.get('motivo', '')}" if isinstance(v_item, dict) else f"• {str(v_item)}"
                c_v = ws_info.cell(row=curr_r, column=1, value=txt)
                c_v.font = FONT_REGULAR
                curr_r += 1
        else:
            ws_info.merge_cells(start_row=curr_r, start_column=1, end_row=curr_r, end_column=6)
            ws_info.cell(row=curr_r, column=1, value="Nenhuma verba excluída formalmente.").font = FONT_REGULAR

        cls._auto_adjust_columns(ws_info)

        # =====================================================================
        # ABA 2: Parâmetros (Tabular PJe-Calc)
        # =====================================================================
        ws_param = wb.create_sheet(title="Parâmetros")
        ws_param.views.sheetView[0].showGridLines = True

        ws_param.merge_cells("A1:E1")
        p_title = ws_param["A1"]
        p_title.value = "PARÂMETROS GERAIS PARA CADASTRO NO PJe-CALC"
        p_title.font = FONT_HEADER
        p_title.fill = HEADER_FILL
        p_title.alignment = Alignment(horizontal="center", vertical="center")

        colunas_headers = ["Campo / Verba", "Parâmetro Final", "Período", "Como tratar no PJe-Calc", "Nota / Reflexos"]
        for idx, col_name in enumerate(colunas_headers, start=1):
            c_h = ws_param.cell(row=3, column=idx, value=col_name)
            c_h.font = FONT_HEADER
            c_h.fill = HEADER_FILL
            c_h.alignment = Alignment(horizontal="center", vertical="center")
            c_h.border = BORDER_THIN

        row_p = 4
        if verbas_def:
            for v in verbas_def:
                refl = v.get("reflexos_deferidos", [])
                refl_str = ", ".join(refl) if isinstance(refl, list) else str(refl)
                
                ws_param.cell(row=row_p, column=1, value=v.get("nome_verba", "-")).font = FONT_BOLD
                ws_param.cell(row=row_p, column=2, value=v.get("base_calculo", "-")).font = FONT_REGULAR
                ws_param.cell(row=row_p, column=3, value=v.get("periodo_apuracao", contrato.get("periodo_contratual", "Todo o pacto"))).font = FONT_REGULAR
                ws_param.cell(row=row_p, column=4, value=f"Divisor: {v.get('divisor', '220')} | Adic: {v.get('percentual_quantidade_valor', '50%')}").font = FONT_REGULAR
                ws_param.cell(row=row_p, column=5, value=f"Reflexos: {refl_str} | Critérios: {v.get('criterios_apuracao', '-')}").font = FONT_REGULAR

                for c in range(1, 6):
                    ws_param.cell(row=row_p, column=c).border = BORDER_THIN
                    ws_param.cell(row=row_p, column=c).alignment = Alignment(wrap_text=True, vertical="top")
                row_p += 1
        else:
            ws_param.merge_cells("A4:E4")
            ws_param["A4"] = "Sem condenação líquida deferida no título executivo."
            ws_param["A4"].font = FONT_REGULAR

        cls._auto_adjust_columns(ws_param)
        wb.save(output_path)
        return output_path

    @classmethod
    def append_ficha_financeira(cls, xlsx_path: Path, ficha_data: Dict[str, Any]) -> Path:
        """Injeta a aba 'Ficha Financeira' no XLSX existente."""
        wb = openpyxl.load_workbook(xlsx_path)

        if "Ficha Financeira" in wb.sheetnames:
            del wb["Ficha Financeira"]

        ws = wb.create_sheet(title="Ficha Financeira")
        ws.views.sheetView[0].showGridLines = True

        colunas_verbas = ficha_data.get("colunas_verbas", [])
        linhas = ficha_data.get("linhas", [])

        # Cabeçalho da Ficha Financeira
        ws.cell(row=1, column=1, value="Competência").font = FONT_HEADER
        ws.cell(row=1, column=1).fill = HEADER_FILL
        ws.cell(row=1, column=1).alignment = Alignment(horizontal="center", vertical="center")

        for col_idx, verba in enumerate(colunas_verbas, start=2):
            c_h = ws.cell(row=1, column=col_idx, value=verba)
            c_h.font = FONT_HEADER
            c_h.fill = HEADER_FILL
            c_h.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        currency_fmt = '#,##0.00;(#,##0.00);"-";@'

        for row_idx, row_item in enumerate(linhas, start=2):
            c_comp = ws.cell(row=row_idx, column=1, value=row_item.get("competencia", ""))
            c_comp.font = FONT_BOLD
            c_comp.alignment = Alignment(horizontal="center")
            c_comp.border = BORDER_THIN

            valores_dict = row_item.get("valores", {})
            for col_idx, verba in enumerate(colunas_verbas, start=2):
                val = valores_dict.get(verba)
                c_val = ws.cell(row=row_idx, column=col_idx)
                c_val.border = BORDER_THIN

                if val is not None and str(val).strip() not in ("-", "", "None"):
                    try:
                        c_val.value = float(str(val).replace(".", "").replace(",", ".")) if isinstance(val, str) else float(val)
                        c_val.number_format = currency_fmt
                        c_val.alignment = Alignment(horizontal="right")
                    except Exception:
                        c_val.value = str(val)
                        c_val.alignment = Alignment(horizontal="center")
                else:
                    c_val.value = "-"
                    c_val.alignment = Alignment(horizontal="center")

        cls._auto_adjust_columns(ws)
        wb.save(xlsx_path)
        return xlsx_path

    @staticmethod
    def _auto_adjust_columns(ws):
        for col in ws.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                v = str(cell.value or '')
                if '\n' in v:
                    v = max(v.split('\n'), key=len)
                max_len = max(max_len, len(v))
            ws.column_dimensions[col_letter].width = min(max(max_len + 4, 15), 65)