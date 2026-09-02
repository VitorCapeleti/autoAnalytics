import os
import re
import sys
import signal
import logging
import threading
from typing import Optional

from database.repository import ProcessRepository
from storage.minio_manager import MinioManager
from pipeline.orchestrator import PipelineOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] (%(threadName)s) %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

stop_event = threading.Event()


def handle_signals(signum, frame):
    logger.info(f"Sinal recebido ({signal.Signals(signum).name}). Finalizando threads suavemente...")
    stop_event.set()


def normalize_process_number(file_name: str) -> Optional[str]:
    """
    Normaliza o identificador do processo a partir do nome do arquivo,
    eliminando prefixos de classe (ATSum, RTOrd), sufixos de instância (_1grau, _2grau)
    e garantindo a extração estrita dos 20 dígitos do padrão CNJ.

    Exemplos:
    - ATSum_1000488-74.2026.5.02.0444_1grau.pdf -> 10004887420265020444
    - 0001248-17.2025.5.08.0118_2_grau.pdf      -> 00012481720255080118
    - 10004887420265020444.pdf                  -> 10004887420265020444
    """
    clean_name = os.path.basename(file_name)

    # 1. Higienização: remove marcadores de instância/grau antes do parsing
    # Trata variações: _1grau, -1grau, _1_grau, _1ºgrau, _2grau, _instancia
    clean_name = re.sub(
        r'[-_]?(?:[123]º?|[123]o?|[123])[-_]?(?:grau|instancia)\b', 
        '', 
        clean_name, 
        flags=re.IGNORECASE
    )

    # 2. Captura estrita da máscara CNJ (7-2.4.1.2.4 = 20 dígitos) com delimitadores opcionais (-, ., _)
    cnj_pattern = re.compile(
        r'(\d{7})[-_.]?(\d{2})[-_.]?(\d{4})[-_.]?(\d)[-_.]?(\d{2})[-_.]?(\d{4})'
    )
    match = cnj_pattern.search(clean_name)
    if match:
        return "".join(match.groups())  # Retorna exatamente os 20 dígitos concatenados

    # 3. Fallback: sequência numérica contínua limitada estritamente a 20 dígitos
    digits_only = "".join(re.findall(r'\d+', clean_name))
    if len(digits_only) >= 20:
        return digits_only[:20]

    return digits_only if len(digits_only) >= 7 else None


def listen_minio_events():
    repo = ProcessRepository()
    storage = MinioManager()

    logger.info("MinIO Bucket Event Notification listener ativo.")
    try:
        events = storage.listen_events()
        for event in events:
            if stop_event.is_set():
                break

            for record in event.get("Records", []):
                object_key = record["s3"]["object"]["key"]
                
                # Processa apenas novos PDFs inseridos na raiz do bucket
                if not object_key.lower().endswith(".pdf"):
                    continue

                process_num = normalize_process_number(object_key)
                if not process_num:
                    logger.warning(f"Arquivo ignorado por falta de identificador processual válido: {object_key}")
                    continue

                registered = repo.register_process(process_num, object_key)
                if registered:
                    logger.info(f"[ENQUEUED] Processo {process_num} enfileirado como PENDENTE.")

    except Exception as e:
        if not stop_event.is_set():
            logger.error(f"Falha no listener MinIO: {e}", exc_info=True)
            stop_event.set()


def main():
    signal.signal(signal.SIGINT, handle_signals)
    signal.signal(signal.SIGTERM, handle_signals)

    # Thread 1: Ingestão contínua de eventos do storage S3
    listener_thread = threading.Thread(target=listen_minio_events, name="MinioListener", daemon=True)
    listener_thread.start()

    # Thread Principal: Execução do loop transacional de workers
    orchestrator = PipelineOrchestrator()
    try:
        orchestrator.run_worker_loop(stop_event=stop_event)
    except Exception as e:
        logger.critical(f"Erro fatal na esteira: {e}", exc_info=True)
    finally:
        logger.info("Encerrando aplicação LexCalc.")
        sys.exit(0)


if __name__ == "__main__":
    main()