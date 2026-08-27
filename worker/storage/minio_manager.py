import os
from minio import Minio
from pathlib import Path

class MinioManager:
    def __init__(self):
        self.client = Minio(
            os.getenv("MINIO_ENDPOINT", "minio:9000"),
            access_key=os.getenv("MINIO_ACCESS_KEY", "admin"),
            secret_key=os.getenv("MINIO_SECRET_KEY", "admin123"),
            secure=os.getenv("MINIO_SECURE", "false").lower() == "true"
        )
        self.bucket_input = "processos-input"
        self.bucket_output = "processos-output"

    def download_file(self, object_key: str, dest_path: Path) -> None:
        self.client.fget_object(self.bucket_input, object_key, str(dest_path))

    def upload_file(self, object_key: str, file_path: Path) -> None:
        self.client.fput_object(self.bucket_output, object_key, str(file_path))
        
    def listen_events(self):
        return self.client.listen_bucket_notification(self.bucket_input, events=["s3:ObjectCreated:*"])