# Automated Integration Tests for Containerized App
from app.config import config
from app.main import run_server

def test_config_defaults():
    assert config.api_port == 8000
    assert config.max_workers >= 1

def test_server_startup():
    assert run_server() is True