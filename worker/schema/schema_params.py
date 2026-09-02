from typing import List, Optional
from pydantic import BaseModel, Field


class IdentificacaoProcesso(BaseModel):
    numero_processo: str = Field(default="N/A", description="Número CNJ unificado")
    reclamante: str = Field(default="N/A", description="Nome completo do autor")
    reclamada: str = Field(default="N/A", description="Razão social das rés/devedoras")
    vara_trt: str = Field(default="N/A", description="Vara do Trabalho e Região do TRT")
    data_ajuizamento: str = Field(default="N/A", description="DD/MM/AAAA")
    fase_processual: str = Field(default="Liquidação de Sentença", description="Fase atual")


class DadosContratuais(BaseModel):
    admissao: str = Field(default="N/A", description="Data de admissão DD/MM/AAAA")
    demissao: str = Field(default="N/A", description="Data de desligamento DD/MM/AAAA")
    modalidade_rescisao: str = Field(default="N/A", description="Ex: Dispensa sem justa causa, Pedido, Rescisão indireta")
    ultimo_salario: str = Field(default="N/A", description="Última remuneração demonstrada nos autos")
    outros_dados_relevantes: Optional[str] = Field(default="", description="Evolução, função, jornada contratual")


class DecisaoFundamentadora(BaseModel):
    ato_processual: str = Field(description="Sentença, Acórdão TRT, Decisão de Embargos")
    id_referencia: str = Field(default="N/A", description="ID da peça no PJe ou Fls.")
    data: str = Field(default="N/A", description="Data do ato processual DD/MM/AAAA")
    efeito_relevante: str = Field(description="Comando com reflexo patrimonial")


class VerbaParametrizada(BaseModel):
    nome_verba: str = Field(description="Nome canônico da verba procedente")
    comando_decisao: str = Field(description="Critério objetivo fixado no comando judicial")
    periodo_apuracao: str = Field(description="Marco prescricional ou período de vigência")
    base_calculo: str = Field(description="Rubricas que compõem a base")
    percentual_quantidade_valor: str = Field(description="Percentual, divisor, adicional ou valor fixo")
    reflexos_deferidos: str = Field(description="Rol taxativo de verbas reflexas deferidas")
    incidencias_particularidades: str = Field(default="N/A", description="Súmulas aplicáveis, OJ 394, etc.")
    deducoes_compensacoes: str = Field(default="N/A", description="Compensação global ou dedução mês a mês autorizada")
    observacoes_calculo: str = Field(default="", description="Determinações ao calculista")


class CriteriosAtualizacaoEncargos(BaseModel):
    juros_correcao_monetaria: str = Field(default="ADC 58 STF (IPCA-E fase pré-judicial e SELIC a partir do ajuizamento)")
    termo_inicial_marco: str = Field(default="Ajuizamento / Vencimento da obrigação")
    fgts_juros: str = Field(default="Depósitos de 8% + 40% rescisória se deferido")
    inss_cota_reclamante: str = Field(default="Dedução na forma da Súmula 368 do TST")
    inss_cota_reclamada: str = Field(default="Encargos patronais conforme legislação previdenciária")
    irrf: str = Field(default="Rendimento Recebido Acumuladamente (RRA - art. 12-A Lei 7.713/88)")
    honorarios_sucumbenciais: str = Field(default="N/A", description="Percentual e base dos honorários")
    honorarios_periciais: str = Field(default="N/A", description="Valor e sucumbente na pretensão pericial")
    custas_outras: str = Field(default="N/A", description="Valor das custas processuais fixadas")


class PontoAtencao(BaseModel):
    divergencias_inconsistencias: str = Field(default="Nenhuma inconsistência material detectada.")
    limitacoes_particularidades: str = Field(default="Observar prescrição quinquenal e limites da inicial (art. 492 CPC).")
    orientacao_especifica_calculista: str = Field(default="")


class DocumentoUtilizado(BaseModel):
    documento: str = Field(default="Documento não identificado", description="Identificação da peça")
    id_fls: str = Field(default="N/A", description="ID do PJe e/ou intervalo de páginas")
    informacao_extraida: str = Field(default="Conteúdo utilizado na fundamentação", description="Dado utilizado na parametrização")


class FichaParametrizacaoSchema(BaseModel):
    requer_digitacao: bool = Field(
        default=False, 
        description="True se houver condenação em horas extras, adicional noturno ou necessidade de apurar cartões/holerites"
    )
    identificacao: IdentificacaoProcesso
    contrato: DadosContratuais
    decisoes_fundamentadoras: List[DecisaoFundamentadora]
    verbas_deferidas: List[VerbaParametrizada]
    atualizacao_encargos: CriteriosAtualizacaoEncargos
    pontos_atencao: PontoAtencao
    documentos_utilizados: List[DocumentoUtilizado]