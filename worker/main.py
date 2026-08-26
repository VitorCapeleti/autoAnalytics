import time
import os

def main():
    print("[*] Worker iniciado com Python 3.12")
    print(f"[*] Conectando ao MinIO em: {os.getenv('MINIO_ENDPOINT')}")
    print(f"[*] Conectando ao Postgres em: {os.getenv('DB_HOST')}")
    
    while True:
        # Loop de consumo da fila
        time.sleep(10)

if __name__ == "__main__":
    main()