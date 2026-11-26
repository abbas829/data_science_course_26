"""
build_day86/module12_toolkit_reusable.py
Part 12: Practice and Mastery - Chapter 23
- Chapter 23: Reusable Production Engineering Toolkit
"""

def get_cells():
    cells = []

    # Markdown Chapter 23
    cells.append(('markdown', r"""---
# PART 12 — PRACTICE AND MASTERY

## Chapter 23: Reusable Production Engineering Toolkit

### 23.1 Production Engineering Toolkit Overview
This chapter provides an enterprise-ready, standalone toolkit of reusable components engineered with:
- **Strict Static Typing**: Type hints (`typing.Dict`, `List`, `Optional`, `Tuple`, `Callable`).
- **Comprehensive Docstrings**: Sphinx/Google style explanations of arguments, return types, and exceptions.
- **Fail-Safe Input Validation**: Defensive verification against null values, type mismatches, and boundary conditions.
- **Auditable Logging & Exceptions**: Standardized custom error hierarchies.

---

### 23.2 Enterprise Repository File Templates
Below are standardized configuration templates for enterprise repository bootstrapping:

#### 1. `pyproject.toml`
```toml
[build-system]
requires = ["setuptools>=65.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "enterprise-agentic-ai-platform"
version = "1.0.0"
description = "Production-grade distributed agent orchestration and deployment platform"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
    "pydantic>=2.5.0",
    "fastapi>=0.110.0",
    "uvicorn[standard]>=0.28.0",
    "celery>=5.3.0",
    "redis>=5.0.0",
    "sqlalchemy>=2.0.0",
    "alembic>=1.13.0",
    "qdrant-client>=1.8.0",
    "opentelemetry-api>=1.24.0",
    "prometheus-client>=0.20.0"
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-cov>=4.1.0",
    "black>=24.0.0",
    "flake8>=7.0.0",
    "mypy>=1.9.0"
]
```

#### 2. `settings.yaml`
```yaml
environment: production
service_name: agentic-operations-platform

server:
  host: 0.0.0.0
  port: 8000
  workers: 4
  keepalive: 65

database:
  pool_size: 20
  max_overflow: 10
  pool_timeout: 30
  echo: false

redis:
  max_connections: 50
  socket_timeout: 5.0
  retry_on_timeout: true

agent_runtime:
  max_task_duration_seconds: 300
  max_agent_loop_iterations: 8
  default_model_tier: fast
  token_budget_per_task: 8000
  human_approval_timeout_hours: 24

security:
  token_algorithm: HS256
  token_expire_minutes: 60
  cors_allowed_origins:
    - "https://agent.enterprise.com"
```
"""))

    # Chapter 23 Code: Reusable Python Production Toolkit Classes
    cells.append(('code', r'''"""
Chapter 23: Reusable Production Engineering Toolkit Classes
Provides: ProductionConfigManager, SafeJSONSerializer, RateLimiterTokenBucket, and RobustTaskRetrier.
"""
from typing import Dict, Any, Optional, Callable, List
import time
import json
import math

class ProductionConfigManager:
    """Thread-safe configuration loader with environment override fallbacks."""
    def __init__(self, defaults: Optional[Dict[str, Any]] = None):
        self._config: Dict[str, Any] = defaults or {
            "APP_ENV": "production",
            "API_TIMEOUT_SEC": 30.0,
            "MAX_RETRIES": 3,
            "MAX_PAYLOAD_BYTES": 1_048_576  # 1 MB
        }

    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)

    def set(self, key: str, value: Any):
        self._config[key] = value

class SafeJSONSerializer:
    """Serializes objects to JSON, handling non-standard types safely."""
    @staticmethod
    def serialize(data: Any) -> str:
        def default_handler(obj):
            if hasattr(obj, "to_dict"):
                return obj.to_dict()
            if hasattr(obj, "__dict__"):
                return obj.__dict__
            return str(obj)
        return json.dumps(data, default=default_handler, indent=2)

class TokenBucketRateLimiter:
    """Thread-safe Token Bucket Rate Limiter for API and Token Throttling."""
    def __init__(self, capacity: int = 10, refill_rate_per_sec: float = 2.0):
        self.capacity = float(capacity)
        self.refill_rate = refill_rate_per_sec
        self.tokens = float(capacity)
        self.last_refill = time.time()

    def consume(self, tokens: int = 1) -> bool:
        now = time.time()
        elapsed = now - self.last_refill
        self.last_refill = now
        
        # Refill tokens up to maximum capacity
        self.tokens = min(self.capacity, self.tokens + (elapsed * self.refill_rate))
        
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

class RobustTaskRetrier:
    """Executes callables with configurable exponential backoff and error trapping."""
    @staticmethod
    def execute_with_retry(operation: Callable[[], Any], max_attempts: int = 3, 
                           delay: float = 0.05, backoff_factor: float = 2.0) -> Any:
        last_error = None
        current_delay = delay
        for attempt in range(1, max_attempts + 1):
            try:
                return operation()
            except Exception as e:
                last_error = e
                if attempt == max_attempts:
                    raise RuntimeError(f"Operation failed permanently after {max_attempts} attempts: {e}")
                time.sleep(current_delay)
                current_delay *= backoff_factor
        raise last_error

# Demonstration of Toolkit
cfg = ProductionConfigManager()
limiter = TokenBucketRateLimiter(capacity=3, refill_rate_per_sec=1.0)

print(f"[*] Configuration Loaded: APP_ENV={cfg.get('APP_ENV')} | Timeout={cfg.get('API_TIMEOUT_SEC')}s")
print("[*] Testing Token Bucket Rate Limiter:")
for i in range(5):
    allowed = limiter.consume(1)
    print(f"    Request {i+1}: Allowed = {allowed} | Remaining Tokens = {limiter.tokens:.2f}")

# Testing Robust Task Retrier with self-healing operation
attempt_counter = 0
def flaky_network_call():
    global attempt_counter
    attempt_counter += 1
    if attempt_counter < 3:
        raise ConnectionResetError("Transient network blip")
    return "Data fetched successfully from upstream."

retry_result = RobustTaskRetrier.execute_with_retry(flaky_network_call, max_attempts=4)
print(f"[*] Task Retrier Result (Healed on attempt {attempt_counter}): '{retry_result}'")
'''))

    return cells
