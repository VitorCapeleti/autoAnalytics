import os
import psycopg2
from typing import Optional, Tuple

class ProcessRepository:
    def __init__(self):
        self.conn_params = {
            "host": os.getenv("DB_HOST", "postgres"),
            "port": os.getenv("DB_PORT", "5432"),
            "dbname": os.getenv("DB_NAME", "lexcalc"),
            "user": os.getenv("DB_USER", "postgres"),
            "password": os.getenv("DB_PASSWORD", "postgres")
        }

    def get_connection(self):
        return psycopg2.connect(**self.conn_params)

    def register_process(self, process_num: str, object_key: str) -> bool:
        query = """
            INSERT INTO processos_fila (process_num, path_input_s3, status)
            VALUES (%s, %s, 'PENDENTE')
            ON CONFLICT (process_num) DO NOTHING;
        """
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, (process_num, object_key))
                inserted = cursor.rowcount > 0
            conn.commit()
        return inserted

    def consume_next_pending(self) -> Optional[Tuple[str, str]]:
        query = """
            UPDATE processos_fila
            SET status = 'PROCESSANDO_PDF', updated_at = NOW()
            WHERE process_num = (
                SELECT process_num
                FROM processos_fila
                WHERE status = 'PENDENTE'
                ORDER BY created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            RETURNING process_num, path_input_s3;
        """
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query)
                record = cursor.fetchone()
            conn.commit()
        return record

    def update_status(self, process_num: str, status: str) -> None:
        query = "UPDATE processos_fila SET status = %s, updated_at = NOW() WHERE process_num = %s"
        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, (status, process_num))
            conn.commit()