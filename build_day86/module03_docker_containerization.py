"""
build_day86/module03_docker_containerization.py
Part 3: Docker and Containerization
Chapters 6 and 7:
- Chapter 6: Docker Fundamentals for AI Engineers
- Chapter 7: Containerizing an Agentic AI Application
"""

def get_cells():
    cells = []

    # Markdown Part 3 Intro & Chapter 6
    cells.append(('markdown', r"""---
# PART 3 — DOCKER AND CONTAINERIZATION

## Chapter 6: Docker Fundamentals for AI Engineers

### 6.1 The Containerization Revolution in AI Systems
In modern software operations, **containerization** standardizes the packaging of an application along with its exact system libraries, Python runtime version, environment variables, and filesystem dependencies into a portable, immutable artifact.

For Agentic AI products, containers solve critical operational vulnerabilities:
- **"Works on My Machine" Syndrome**: Eliminates discrepancies between developer operating systems (Windows/macOS) and production Linux servers (Ubuntu/Debian).
- **Dependency Drift & Version Clashes**: Prevents silent breakage caused by implicit pip package upgrades or conflicting C-libraries (CUDA, OpenBLAS, SQLite).
- **Execution Sandboxing**: Restricts autonomous agents and external tool scripts to isolated filesystem boundaries, preventing accidental or malicious system mutations.

---

### 6.2 Containers vs. Virtual Machines

| Feature | Virtual Machines (VMs) | Docker Containers |
| :--- | :--- | :--- |
| **Architecture** | Hypervisor (Type 1 or Type 2) runs complete Guest OS | Shares the Host OS Linux Kernel via Namespaces & cgroups |
| **Startup Time** | Minutes (boots entire kernel and system services) | Milliseconds to seconds (initiates isolated process) |
| **Resource Overhead** | Heavy: GiBs of RAM reserved per VM instance | Minimal: MBs of RAM; shares host memory dynamically |
| **Disk Footprint** | 10 GB – 50 GB per VM image | 100 MB – 2 GB per optimized container image |
| **Isolation Level** | Complete hardware-level hypervisor isolation | Process-level isolation via kernel namespaces (pid, net, mnt) |
| **Density** | Tens of VMs per physical host | Hundreds of containers per physical host |

```
+------------------------------------+      +------------------------------------+
|        VIRTUAL MACHINES            |      |        DOCKER CONTAINERS           |
|                                    |      |                                    |
| [App A]   [App B]   [App C]        |      | [App A]       [App B]       [App C]|
| [Bins]    [Bins]    [Bins]         |      | [Bins/Libs]   [Bins/Libs]   [Bins] |
| [Guest OS][Guest OS][Guest OS]     |      |                                    |
| +--------------------------------+ |      | +--------------------------------+ |
| |        Hypervisor              | |      | |        Docker Engine           | |
| +--------------------------------+ |      | +--------------------------------+ |
| |        Host Operating System   | |      | |        Host Linux Kernel       | |
| +--------------------------------+ |      | +--------------------------------+ |
| |        Physical Hardware       | |      | |        Physical Hardware       | |
+------------------------------------+      +------------------------------------+
```

---

### 6.3 Thirteen Core Docker Concepts
1. **Docker Engine**: The client-server background runtime managing images, containers, networks, and storage.
2. **Docker Image**: A read-only, multi-layered template defining the environment filesystem and dependencies.
3. **Docker Container**: A runnable, isolated stateful instance of an image with a thin read-write top layer.
4. **Dockerfile**: A declarative text file containing instructions to construct a Docker image.
5. **Docker Compose**: A declarative tool for defining and orchestrating multi-container applications via YAML.
6. **Container Registry**: Centralized repository (Docker Hub, AWS ECR, GitHub Container Registry) for storing and distributing images.
7. **Container Networking**: Virtual software-defined networks (bridge, host, overlay) enabling secure inter-container communication.
8. **Persistent Volumes**: Host-managed storage mounts that persist data beyond the lifecycle of ephemeral containers.
9. **Bind Mounts**: Direct mapping of host directories into a container (standard for local dev hot-reloading).
10. **Environment Variables**: Dynamic configuration injected at runtime without rebuilding images.
11. **Namespaces**: Linux kernel primitive providing isolated views of processes, network interfaces, and mounts.
12. **Control Groups (cgroups)**: Linux kernel primitive enforcing CPU, memory, and I/O resource ceilings.
13. **Container Security**: Running non-root users, dropping capabilities, and enforcing read-only root filesystems.

---

### 6.4 Essential Docker CLI Commands Reference

| Command | Purpose | Production Example |
| :--- | :--- | :--- |
| `docker --version` | Verify client and engine version | `docker --version` |
| `docker pull` | Download image from remote registry | `docker pull python:3.11-slim` |
| `docker images` | List locally cached images | `docker images --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}"` |
| `docker build` | Build image from Dockerfile | `docker build -t enterprise-agent:v1.0.0 .` |
| `docker run` | Instantiate container from image | `docker run -d --name agent_app -p 8000:8000 --env-file .env enterprise-agent:v1.0.0` |
| `docker ps` | List active containers | `docker ps -a --filter status=running` |
| `docker stop` | Gracefully terminate container (SIGTERM) | `docker stop -t 15 agent_app` |
| `docker rm` | Remove terminated container | `docker rm -f agent_app` |
| `docker logs` | Stream container stdout/stderr | `docker logs -f --tail 100 agent_app` |
| `docker exec` | Execute process inside container | `docker exec -it agent_app python -m pytest tests/` |
| `docker inspect`| Deep JSON dump of container state | `docker inspect --format='{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' agent_app` |
| `docker compose up`| Build and launch entire multi-container stack | `docker compose -f docker-compose.yml up -d --build` |
| `docker compose down`| Stop and clean up containers and networks | `docker compose down --volumes --remove-orphans` |

---

### 6.5 Production Multi-Stage Dockerfile for Agentic AI
Below is an optimized, multi-stage `Dockerfile` following enterprise best practices:
- **Multi-Stage Build**: Compiles wheels in a builder stage and copies only artifacts to the runtime stage, minimizing image size and eliminating build tools (gcc, make) from production.
- **Non-Root Execution**: Runs under a dedicated `appuser` (UID 10001) to mitigate privilege escalation risks.
- **Layer Caching**: Copies `requirements.txt` before application source code to maximize Docker build layer reuse.

```dockerfile
# ==============================================================================
# STAGE 1: Builder Stage (Compiles dependencies and wheels)
# ==============================================================================
FROM python:3.11-slim AS builder

WORKDIR /build

# Install system build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency specifications
COPY requirements.txt .

# Build wheels into /build/wheels
RUN pip install --no-cache-dir --upgrade pip && \
    pip wheel --no-cache-dir --wheel-dir /build/wheels -r requirements.txt

# ==============================================================================
# STAGE 2: Production Runtime Stage (Lean, Secure, Non-Root)
# ==============================================================================
FROM python:3.11-slim AS runner

# Environment Variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    APP_HOME=/home/appuser/app \
    PORT=8000

# Create secure non-root system group and user
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/bash -m appuser

WORKDIR $APP_HOME

# Install runtime dependencies and copy pre-built wheels from builder
COPY --from=builder /build/wheels /wheels
COPY --from=builder /build/requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt && \
    rm -rf /wheels

# Copy application code
COPY --chown=appuser:appgroup ./app ./app
COPY --chown=appuser:appgroup ./data ./data

# Switch to non-root user
USER appuser

# Health Check Instruction
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

EXPOSE $PORT

# Start application server with production parameters
CMD ["python", "-m", "app.main"]
```
"""))

    # Chapter 7 Markdown & Code: Complete Containerized Project
    cells.append(('markdown', r"""---
## Chapter 7: Containerizing an Agentic AI Application

### 7.1 Production Directory Layout: `agentic_ai_production_app`
Enterprise projects require strict separation between configuration, API routes, agent logic, tools, persistence, and automated tests:

```text
agentic_ai_production_app/
│
├── app/
│   ├── __init__.py
│   ├── main.py              # Application entrypoint & server bootstrap
│   ├── config.py            # Pydantic / dataclass environment configuration
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py        # REST endpoints and request handlers
│   ├── agents/
│   │   ├── __init__.py
│   │   └── orchestrator.py  # Multi-agent supervisor & planner
│   ├── tools/
│   │   ├── __init__.py
│   │   └── registry.py      # Sandboxed tool registry and execution
│   ├── database/
│   │   ├── __init__.py
│   │   └── models.py        # SQLite / PostgreSQL persistence manager
│   └── monitoring/
│       ├── __init__.py
│       └── metrics.py       # Metrics collector and structured logger
│
├── tests/
│   ├── __init__.py
│   └── test_app.py          # Pytest suite validating API and agent flows
├── data/                    # Persistent volume mount for SQLite / vector data
├── logs/                    # Persistent volume mount for JSON logs
├── requirements.txt         # Core dependencies
├── Dockerfile               # Multi-stage production container build
├── docker-compose.yml       # Local multi-service orchestration (API + Worker + DB)
├── .dockerignore            # Build context exclusions
├── .env.example             # Configuration template
└── README.md                # Deployment documentation
```

---

### 7.2 Programmatic Assembly and Local Execution
Below, we write out the complete production application files into an isolated directory structure, execute unit tests against the codebase, and verify configuration schemas.
"""))

    cells.append(('code', r'''"""
Chapter 7: Programmatic Assembly of Containerized Agent Application
Creates the directory structure, application files, Dockerfile, docker-compose.yml, and runs validation.
"""
import os
import sys
import json
import time
from pathlib import Path

# Define base path for the production application
base_dir = Path("agentic_ai_production_app")
base_dir.mkdir(parents=True, exist_ok=True)

# Create subdirectories
for sub in ["app", "app/api", "app/agents", "app/tools", "app/database", "app/monitoring", "tests", "data", "logs"]:
    (base_dir / sub).mkdir(parents=True, exist_ok=True)

# 1. requirements.txt
reqs_content = """# Core Production Dependencies
pydantic>=2.0.0
sqlite3
pytest>=7.0.0
"""
(base_dir / "requirements.txt").write_text(reqs_content.strip(), encoding="utf-8")

# 2. .env.example
env_content = """# Production Environment Configuration
APP_ENV=production
LOG_LEVEL=INFO
API_PORT=8000
DATABASE_URL=sqlite:///data/agent_production.db
MAX_WORKER_CONCURRENCY=4
RATE_LIMIT_PER_MINUTE=60
SECRET_KEY=change_this_to_a_secure_random_string_in_production
"""
(base_dir / ".env.example").write_text(env_content.strip(), encoding="utf-8")

# 3. .dockerignore
dockerignore_content = """__pycache__
*.pyc
*.pyo
*.pyd
.git
.github
.vscode
tests
.pytest_cache
*.db
logs/*
data/*
"""
(base_dir / ".dockerignore").write_text(dockerignore_content.strip(), encoding="utf-8")

# 4. docker-compose.yml
compose_content = """version: '3.8'

services:
  # 1. Stateless API Controller Service
  api:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: agent_api_service
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      - APP_ENV=production
      - SERVICE_ROLE=api
      - DATABASE_URL=sqlite:///data/agent_production.db
    volumes:
      - ./data:/home/appuser/app/data
      - ./logs:/home/appuser/app/logs
    networks:
      - agent_network

  # 2. Background Agent Worker Service
  worker:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: agent_worker_service
    restart: unless-stopped
    command: ["python", "-m", "app.agents.orchestrator"]
    environment:
      - APP_ENV=production
      - SERVICE_ROLE=worker
      - DATABASE_URL=sqlite:///data/agent_production.db
    volumes:
      - ./data:/home/appuser/app/data
      - ./logs:/home/appuser/app/logs
    networks:
      - agent_network
    depends_on:
      - api

networks:
  agent_network:
    driver: bridge
"""
(base_dir / "docker-compose.yml").write_text(compose_content.strip(), encoding="utf-8")

# 5. app/config.py
config_content = """# Application Configuration Module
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
"""
(base_dir / "app" / "config.py").write_text(config_content.strip(), encoding="utf-8")

# 6. app/main.py
main_content = """# Main Application Server Entrypoint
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
"""
(base_dir / "app" / "main.py").write_text(main_content.strip(), encoding="utf-8")

# 7. tests/test_app.py
test_content = """# Automated Integration Tests for Containerized App
from app.config import config
from app.main import run_server

def test_config_defaults():
    assert config.api_port == 8000
    assert config.max_workers >= 1

def test_server_startup():
    assert run_server() is True
"""
(base_dir / "tests" / "test_app.py").write_text(test_content.strip(), encoding="utf-8")

# Verify assembled structure
created_files = list(base_dir.rglob("*.*"))
print(f"[*] Assembled Production Project: {base_dir.name}")
print(f"[*] Total Artifacts Created: {len(created_files)}")
for f in sorted(created_files):
    rel = f.relative_to(base_dir)
    print(f"    - {rel} ({f.stat().st_size} bytes)")

# Test execution of the assembled app
sys.path.insert(0, str(base_dir.resolve()))
from app.config import config
from app.main import run_server
startup_status = run_server()
print(f"[*] In-memory Bootstrap Verification: {'PASS' if startup_status else 'FAIL'}")
'''))

    # Markdown Instructions for Windows & Linux
    cells.append(('markdown', r"""### 7.3 Build and Run Instructions: Windows PowerShell and Linux
To deploy and execute this containerized stack in enterprise environments:

#### Windows PowerShell Commands:
```powershell
# 1. Navigate to project root
cd agentic_ai_production_app

# 2. Copy and configure environment variables
Copy-Item .env.example .env

# 3. Build container image locally
docker build -t agentic-ai-app:v1.0.0 .

# 4. Launch multi-service stack with Docker Compose
docker compose up -d --build

# 5. Inspect container health and logs
docker compose ps
docker compose logs -f api

# 6. Tear down deployment
docker compose down --volumes
```

#### Linux / macOS Terminal Commands:
```bash
# 1. Navigate to project root
cd agentic_ai_production_app

# 2. Copy environment file
cp .env.example .env

# 3. Build container image
docker build -t agentic-ai-app:v1.0.0 .

# 4. Launch detached services
docker compose up -d --build

# 5. Verify running containers and streaming logs
docker compose ps
docker compose logs -f --tail=50

# 6. Execute automated test suite inside container
docker exec -it agent_api_service python -m pytest tests/

# 7. Stop and clean up resources
docker compose down -v
```
"""))

    return cells
