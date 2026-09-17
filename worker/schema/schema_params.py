from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class IdentificacaoProcesso(BaseModel):
    numero_processo: str = Field(default="", description="Número do processo no padrão CNJ")
    reclamante: str = Field(default="", description="Nome do Autor / Reclamante")
    reclamada: str = Field(default="", description="Nome da Ré / Reclamada")
    vara_trt: str = Field(default="", description="Vara do Trabalho e Tribunal de Origem")
    data_ajuizamento: str = Field(default="", description="Data de distribuição/ajuizamento")
    fase_processual: str = Field(default="Fase de Conhecimento", description="Fase processual atual")
    data_transito_julgado: str = Field(default="Pendente / Fase Recursal", description="Trânsito em julgado ou fase recursal")

class DadosContratuais(BaseModel):
    data_admissao: str = Field(default="Não informada", description="Data de admissão do trabalhador")
    data_demissao: str = Field(default="Não informada", description="Data de demissão/rescisão")
    funcao: str = Field(default="Não informada", description="Cargo ou função exercida")
    remuneracao_base: str = Field(default="Não informada", description="Último salário ou evolução salarial reconhecida")
    periodo_contratual: str = Field(default="Todo o pacto", description="Período do vínculo de emprego")

class VerbaParametrizada(BaseModel):
    citacao_sentenca: str = Field(description="Obrigatório: Copie entre aspas o trecho exato da sentença que defere e fixa os parâmetros desta verba.")
    nome_verba: str = Field(description="Nome da verba (ex: Horas Extras, Intervalo Intrajornada, Diferenças Salariais, Adicional Noturno)")
    tipo_procedencia: str = Field(default="Procedente em Parte", description="'Procedente' ou 'Procedente em Parte'")
    comando_decisao: str = Field(default="", description="Comando condenatório do juiz: o que exatamente foi deferido na fundamentação/dispositivo")
    base_calculo: str = Field(default="Remuneração global (Súmula 264 TST)", description="Base salarial expressa na decisão")
    periodo_apuracao: str = Field(default="Todo o pacto", description="Marco temporal de apuração da verba")
    divisor: str = Field(default="220", description="Divisor fixado (ex: 220, 200, 180)")
    percentual_quantidade_valor: str = Field(default="50%", description="Percentual do adicional, quantidade de horas ou valor deferido")
    reflexos_deferidos: List[str] = Field(default_factory=list, description="Lista de reflexos expressamente autorizados (ex: DSR, 13º, férias + 1/3, FGTS + 40%, aviso prévio)")
    criterios_apuracao: str = Field(default="Dedução global (OJ 415), dias trabalhados", description="Critérios de dedução, cartões válidos, evolução, etc.")

class CriteriosAtualizacaoEncargos(BaseModel):
    juros_correcao_monetaria: str = Field(default="ADC 58 STF (IPCA-E fase pré-judicial e SELIC a partir do ajuizamento)")
    termo_inicial_marco: str = Field(default="Ajuizamento / Vencimento da obrigação")
    fgts_juros: str = Field(default="Depósitos de 8% + 40% rescisória se deferido")
    inss_cota_reclamante: str = Field(default="Dedução na forma da Súmula 368 do TST")
    inss_cota_reclamada: str = Field(default="Encargos patronais conforme legislação previdenciária")
    irrf: str = Field(default="Rendimento Recebido Acumuladamente (RRA - art. 12-A Lei 7.713/88)")
    honorarios_sucumbenciais: str = Field(default="N/A", description="Percentual e base dos honorários")
    honorarios_periciais: str = Field(default="N/A", description="Valor e sucumbente na pretensão pericial")
    custas_processuais: str = Field(default="A cargo da reclamada", description="Valor e responsabilidade das custas")
    custas_outras: str = Field(default="N/A", description="Valor das custas processuais fixadas")

class DocumentoUtilizado(BaseModel):
    documento: str = Field(default="Documento não identificado", description="Identificação da peça")
    id_fls: str = Field(default="N/A", description="ID do PJe e/ou intervalo de páginas")
    informacao_extraida: str = Field(default="Conteúdo utilizado na fundamentação", description="Dado utilizado na parametrização")

class VerbaNaoIntegrante(BaseModel):
    verba: str = Field(description="Título do pedido indeferido/extinto")
    motivo: str = Field(default="", description="Razão sucinta do indeferimento na sentença/acórdão")

class FichaParametrizacaoSchema(BaseModel):
    analise_preliminar: str = Field(description="Raciocínio obrigatório: Resuma em 1 parágrafo quem ganhou a ação, quais os dados do contrato (admissão/demissão/função) citados no texto, e quais verbas foram expressamente deferidas no dispositivo da sentença. Faça isso antes de preencher os demais campos.")
    identificacao: IdentificacaoProcesso = Field(default_factory=IdentificacaoProcesso)
    contrato: DadosContratuais = Field(default_factory=DadosContratuais)
    
    verbas_deferidas: List[VerbaParametrizada] = Field(
        default_factory=list,
        description="Lista de TODAS as verbas deferidas ou PARCIALMENTE DEFERIDAS (com qualquer condenação pecuniária)"
    )
    
    verbas_nao_integrantes: List[VerbaNaoIntegrante] = Field(
        default_factory=list,
        description="Lista de pedidos que foram TOTALMENTE REJEITADOS / INDEFERIDOS na sentença/acórdão"
    )
    
    atualizacao_encargos: CriteriosAtualizacaoEncargos = Field(default_factory=CriteriosAtualizacaoEncargos)
    documentos_utilizados: List[DocumentoUtilizado] = Field(default_factory=list)
    
    resultado_acao: str = Field(
        default="Procedente em Parte",
        description="'Procedente em Parte', 'Procedente' ou 'Totalmente Improcedente'"
    )
    motivo_improcedencia_total: str = Field(
        default="", 
        description="Preencher SOMENTE se 100% dos pedidos tiverem sido julgados improcedentes"
    )
    
    requer_cartao_ponto: bool = Field(default=False)
    requer_ficha_financeira: bool = Field(default=False)