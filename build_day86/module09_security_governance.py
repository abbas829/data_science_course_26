"""
build_day86/module09_security_governance.py
Part 9: Security and Production Governance
Chapters 19 and 20:
- Chapter 19: Securing Production AI Infrastructure
- Chapter 20: Production AI Governance and Risk Management
"""

def get_cells():
    cells = []

    # Markdown Part 9 Intro & Chapter 19
    cells.append(('markdown', r"""---
# PART 9 — SECURITY AND PRODUCTION GOVERNANCE

## Chapter 19: Securing Production AI Infrastructure

### 19.1 Threat Modeling for Autonomous Agentic Systems
Autonomous AI agents possess read and write capabilities across databases, filesystems, and cloud APIs. This creates a significantly expanded attack surface compared to passive conversational models:

```
[Attacker / Malicious Prompt] ---> [Direct / Indirect Prompt Injection]
                                                 |
                                     [Agent Planner & Tools]
                                                 |
         +---------------------------------------+---------------------------------------+
         |                                       |                                       |
[Privilege Escalation / Data Exfiltration]  [Unauthorized Mutation]       [Denial of Wallet / Quota]
- Extract internal credentials / PII       - Execute unauthorized DELETE  - Trigger infinite recursive
- Query sensitive tables via SQL           - Spin up expensive GPU VMs     tool-call loops
```

---

### 19.2 Twenty Core Enterprise Security Controls
1. **Authentication (AuthN)**: Cryptographic identity verification via OAuth 2.0, OpenID Connect (OIDC), or mutual TLS (mTLS).
2. **Authorization (AuthZ)**: Verifying caller permissions per endpoint.
3. **Role-Based Access Control (RBAC)**: Assigning granular roles (`admin`, `operator`, `auditor`, `user`) with least-privilege scoping.
4. **API Key Management**: Rotating, hashing (bcrypt/SHA-256), and scoping API tokens.
5. **Secrets Management**: Dynamic runtime secret injection (AWS Secrets Manager, HashiCorp Vault); zero secrets in code or Docker images.
6. **Environment Isolation**: Strictly segmenting development, staging, and production environment variables.
7. **Encryption at Rest**: AES-256 encryption across all persistent volumes, relational databases, vector stores, and S3 buckets.
8. **Encryption in Transit**: Enforcing TLS 1.3 for all ingress traffic and internal inter-service gRPC communication.
9. **Database Security**: Enforcing parameterized SQL queries and database user least privilege (no application connecting as `postgres` superuser).
10. **Container Hardening**: Dropping all root capabilities (`cap-drop=ALL`), non-root execution, and read-only container root filesystems.
11. **Network Segmentation**: Placing databases and worker nodes in private subnets with zero public internet ingress.
12. **Immutable Audit Logging**: Recording every state mutation and tool execution in append-only audit tables.
13. **PII Masking & Redaction**: Automatically identifying and scrubbing Personally Identifiable Information (SSNs, emails, credit cards) before sending data to external LLMs.
14. **Data Retention Policies**: Automated scheduled purging of historical conversation buffers and task payloads to satisfy GDPR/CCPA.
15. **Prompt Injection Defenses**: Rigorous input sanitization, delimiter isolation, and secondary prompt classification guardrails.
16. **Tool Permission Boundaries**: Explicit whitelisting of allowed tools per agent role; disabling dynamic code execution tools in customer-facing roles.
17. **Model Output Validation**: Enforcing strict Pydantic/JSON-Schema validation on model completions before invoking downstream actions.
18. **Rate Limiting & DoS Mitigation**: Token-bucket and leaky-bucket algorithms preventing Denial of Wallet (DoW) attacks.
19. **Human-in-the-Loop (HITL) Gates**: Requiring authenticated manual operator approval for all irreversible or high-financial-impact operations.
20. **Software Supply Chain Security**: Automated scanning of third-party Python dependencies (pip-audit, Dependabot) and container images (Trivy).
"""))

    # Chapter 19 Code: Practical Security Implementation
    cells.append(('code', r'''"""
Chapter 19: Security and Governance Framework Implementation
Implements: RBAC Engine, Secret Masker, PII Redactor, Tool Allowlist, and HITL Approval Gate.
"""
from typing import Dict, List, Set, Any, Optional
import re
import time
import uuid

# 1. PII Redaction & Secret Masking
class SecuritySanitizer:
    """Detects and masks sensitive credentials, tokens, and PII."""
    EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    API_KEY_PATTERN = re.compile(r'\b(sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,})\b')
    SSN_PATTERN = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')

    @classmethod
    def redact_pii(cls, text: str) -> str:
        text = cls.EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
        text = cls.API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
        text = cls.SSN_PATTERN.sub("[REDACTED_SSN]", text)
        return text

# 2. Role-Based Access Control (RBAC) Engine
class RBACManager:
    """Enforces least-privilege role permissions."""
    ROLE_PERMISSIONS: Dict[str, Set[str]] = {
        "viewer": {"tasks:read", "metrics:read"},
        "operator": {"tasks:read", "tasks:submit", "tasks:cancel", "tools:standard"},
        "admin": {"tasks:read", "tasks:submit", "tasks:cancel", "tools:standard", "tools:privileged", "system:configure"}
    }

    @classmethod
    def is_authorized(cls, user_role: str, required_permission: str) -> bool:
        permissions = cls.ROLE_PERMISSIONS.get(user_role, set())
        return required_permission in permissions

# 3. Tool Allowlist and Permission Boundaries
class SecureToolRegistry:
    def __init__(self):
        self._standard_tools: Set[str] = {"search_docs", "format_json", "calculator"}
        self._privileged_tools: Set[str] = {"restart_cluster", "modify_database", "delete_s3_bucket"}

    def validate_tool_invocation(self, tool_name: str, user_role: str) -> bool:
        if tool_name in self._standard_tools:
            return RBACManager.is_authorized(user_role, "tools:standard")
        elif tool_name in self._privileged_tools:
            return RBACManager.is_authorized(user_role, "tools:privileged")
        return False  # Tool not registered

# 4. Human-in-the-Loop (HITL) Approval Workflow
class HumanApprovalManager:
    """Manages asynchronous human authorization gates for high-risk operations."""
    def __init__(self):
        self.pending_approvals: Dict[str, Dict[str, Any]] = {}

    def request_approval(self, task_id: str, action: str, details: Dict[str, Any]) -> str:
        approval_id = f"appr_{uuid.uuid4().hex[:8]}"
        self.pending_approvals[approval_id] = {
            "approval_id": approval_id,
            "task_id": task_id,
            "action": action,
            "details": details,
            "status": "PENDING",
            "requested_at": time.time()
        }
        return approval_id

    def resolve_approval(self, approval_id: str, approved: bool, reviewer_id: str) -> Dict[str, Any]:
        if approval_id not in self.pending_approvals:
            raise KeyError(f"Approval request {approval_id} not found.")
        
        record = self.pending_approvals[approval_id]
        record["status"] = "APPROVED" if approved else "REJECTED"
        record["reviewed_by"] = reviewer_id
        record["resolved_at"] = time.time()
        return record

# Demonstration of Security Controls
sanitizer = SecuritySanitizer()
tool_reg = SecureToolRegistry()
approval_mgr = HumanApprovalManager()

# 1. PII & Secret Redaction
raw_log = "User contact: alice@enterprise.ai with token sk-992384719283749182374 and SSN 123-45-6789"
clean_log = sanitizer.redact_pii(raw_log)
print("[1] PII & Secret Redaction Test:")
print("    Original:", raw_log)
print("    Sanitized:", clean_log)

# 2. RBAC & Tool Permissions
print("\n[2] RBAC Tool Permission Validation:")
print("    Viewer calling 'format_json':", tool_reg.validate_tool_invocation("format_json", user_role="viewer"))
print("    Operator calling 'format_json':", tool_reg.validate_tool_invocation("format_json", user_role="operator"))
print("    Operator calling 'modify_database':", tool_reg.validate_tool_invocation("modify_database", user_role="operator"))
print("    Admin calling 'modify_database':", tool_reg.validate_tool_invocation("modify_database", user_role="admin"))

# 3. HITL Gate Triggering
approval_id = approval_mgr.request_approval(
    task_id="task_881",
    action="restart_cluster",
    details={"target_cluster": "k8s-prod-us-east-1", "reason": "Node memory leak"}
)
print(f"\n[3] Triggered HITL Approval Gate: ID = {approval_id}")
resolved = approval_mgr.resolve_approval(approval_id, approved=True, reviewer_id="sec_lead_bob")
print(f"    Resolved Status: {resolved['status']} by {resolved['reviewed_by']}")
'''))

    # Markdown Chapter 20: Governance and Risk Management
    cells.append(('markdown', r"""---
## Chapter 20: Production AI Governance and Risk Management

### 20.1 Enterprise AI Governance Framework
Deploying autonomous agents in enterprise operations requires compliance with global regulatory standards (EU AI Act, NIST AI Risk Management Framework, SOC 2 Type II, ISO/IEC 42001):
- **Explainability**: Agents must emit auditable chain-of-thought traces explaining why a specific tool or conclusion was reached.
- **Fairness & Bias**: Systematic testing of agent decisions across demographic slices to prevent disparate impact.
- **Model & Prompt Version Control**: Every prompt template, system instruction, and model checkpoint must be tagged in Git with deterministic semantic versions (e.g., `prompt-v2.1.4`).
- **Incident Management**: Formal escalation paths for autonomous agent rogue actions or data leakage.

---

### 20.2 Enterprise AI Risk Register
A formal Risk Register quantifies operational vulnerabilities, establishes mitigations, and tracks residual risk:

| Risk ID | Risk Description | Severity (1-5) | Likelihood (1-5) | Risk Score ($S \times L$) | Mitigation Strategy | Owner | Residual Risk |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| **RSK-01** | Indirect Prompt Injection via ingested web/RAG content | 5 | 4 | **20** | Delimiter isolation, separate validation agent, strict tool allowlists | SecOps | Low (4) |
| **RSK-02** | Denial of Wallet (DoW) via recursive agent execution loops | 4 | 4 | **16** | Hard execution step ceilings (max 10 steps), strict token budget caps | SRE | Low (4) |
| **RSK-03** | Unauthorized database mutation via code generation agent | 5 | 3 | **15** | Read-only database replica credentials, sandboxed execution | AppSec | Low (5) |
| **RSK-04** | PII / Secret Leakage to external public model provider APIs | 5 | 3 | **15** | Pre-flight regex and NER redaction pipeline, enterprise BAA contracts | Privacy | Low (5) |
| **RSK-05** | Hallucinated answers presented to clients as factual reality | 4 | 3 | **12** | RAG retrieval grounding thresholds, citation tracking, verification | AI Team | Med (6) |
| **RSK-06** | Third-party LLM outage causing complete application downtime | 4 | 3 | **12** | Multi-provider fallback gateway, regional failover, circuit breakers | SRE | Low (4) |
| **RSK-07** | Dependency vulnerability in third-party Python package | 4 | 3 | **12** | Automated Dependabot and pip-audit scanning in CI/CD pipeline | DevOps | Low (4) |
| **RSK-08** | Stale RAG index returning obsolete compliance documentation | 3 | 3 | **9** | Automated document versioning and incremental re-indexing pipelines | Data Eng | Low (3) |
| **RSK-09** | Worker starvation during unexpected traffic spikes | 3 | 3 | **9** | Queue-based decoupling with Kubernetes Horizontal Pod Autoscaler (KEDA)| DevOps | Low (3) |
| **RSK-10** | Unaudited manual override of human approval gates | 4 | 2 | **8** | Cryptographically signed, append-only SQLite/PostgreSQL audit logs | Compliance | Low (2) |
"""))

    return cells
