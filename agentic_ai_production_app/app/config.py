# Application Configuration Module
import os
from dataclasses import dataclass

@dataclass
class AppConfig:
    env: str = os.getenv("APP_ENV", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    db_path: str = os.getenv("DATABASE_URL", "sqlite:///data/agent_production.db").replace("sqlite:///", "")
    max_workers: int = int(os.getenv("MAX_WORKER_CONCURRENCY", "4"))

config = AppConfig()