import re
import sys
import os
import logging
import threading
from worker.database.repository import ProcessRepository
from worker.storage.minio_manager import MinioManager
from worker.pipeline.orchestrator import PipelineOrchestrator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def listen_minio_events():
    repo = ProcessRepository()
    storage = MinioManager()
    
    logger.info("Iniciando S3 listener (MinIO)...")
    try:
        events = storage.listen_events()
        for event in events:
            for record in event.get("Records", []):
                object_key = record["s3"]["object"]["key"]
                
                base_name = os.path.basename(object_key)
                process_num = "".join(re.findall(r'\d+', base_name))
                
                if process_num:
                    if repo.register_process(process_num, object_key):
                        logger.info(f"Enfileirado PENDENTE: {process_num} ({object_key})")
                else:
                    logger.warning(f"Arquivo ignorado (sem ID numérico): {object_key}")
    except Exception as e:
        logger.error(f"Falha no listener do MinIO: {e}")
        sys.exit(1)

def main():
    listener_thread = threading.Thread(target=listen_minio_events, daemon=True)
    listener_thread.start()

    orchestrator = PipelineOrchestrator()
    orchestrator.run_worker_loop()

if __name__ == "__main__":
    main()