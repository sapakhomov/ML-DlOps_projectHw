"""Чтение данных напрямую из S3-совместимого хранилища (Yandex Object Storage) через boto3."""
from __future__ import annotations

import io
import os
from urllib.parse import urlparse

import boto3
import pandas as pd
from botocore.config import Config

DEFAULT_ENDPOINT = "https://storage.yandexcloud.net"
DEFAULT_BUCKET = "mlops26-course-bucket"
DEFAULT_KEY = "prepared/listings.csv"


def get_s3_client():
    """Клиент S3. Ключи берутся ТОЛЬКО из переменных окружения
    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (в коде и образе их нет)."""
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", DEFAULT_ENDPOINT),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        config=Config(retries={"max_attempts": 5, "mode": "standard"}),
    )


def resolve_location() -> tuple[str, str]:
    """bucket/key из S3_URI (s3://bucket/key) либо из S3_BUCKET + S3_KEY."""
    uri = os.getenv("S3_URI")
    if uri:
        p = urlparse(uri)
        return p.netloc, p.path.lstrip("/")
    return os.getenv("S3_BUCKET", DEFAULT_BUCKET), os.getenv("S3_KEY", DEFAULT_KEY)


def read_csv_from_s3(bucket: str | None = None, key: str | None = None) -> pd.DataFrame:
    """Читает CSV из S3 в DataFrame без сохранения файла на диск."""
    if bucket is None or key is None:
        bucket, key = resolve_location()
    obj = get_s3_client().get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))
