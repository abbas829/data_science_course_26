# Main Application Server Entrypoint
import sys
import time
from app.config import config

def run_server():
    print(f"[*] Starting Agentic AI Production Service on port {config.api_port} [ENV={config.env}]")
    print(f"[*] Database Path: {config.db_path}")
    print(f"[*] Background Worker Concurrency: {config.max_workers}")
    print("[*] Health and Metrics Endpoints initialized.")
    return True

if __name__ == "__main__":
    run_server()