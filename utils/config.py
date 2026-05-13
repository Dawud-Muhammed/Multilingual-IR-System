import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    db_host: str = os.getenv("DB_HOST", "localhost")
    db_port: str = os.getenv("DB_PORT", "3306")
    db_user: str = os.getenv("DB_USER", "root")
    db_password: str = os.getenv("DB_PASSWORD", "")
    db_name: str = os.getenv("DB_NAME", "multilingual_ir")
    secret_key: str = os.getenv("SECRET_KEY", "change-me")
    app_env: str = os.getenv("APP_ENV", "development")


settings = Settings()
