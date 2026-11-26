"""
build_day87/module02_multitenancy_auth_db.py
Part 2: Multi-Tenant Application Engineering
Chapters 4, 5, and 6:
- Chapter 4: Multi-Tenant SaaS Architecture
- Chapter 5: Advanced User Management and Authentication
- Chapter 6: SaaS Database Architecture
"""

def get_cells():
    cells = []

    # Chapter 4 Markdown
    cells.append(('markdown', r"""---
# PART 2 — MULTI-TENANT APPLICATION ENGINEERING

## Chapter 4: Multi-Tenant SaaS Architecture

### 4.1 What is Multi-Tenancy and Why Isolation Matters
**Multi-tenancy** is a software architecture in which a single instance of an application serves multiple customer organizations (**tenants**). A tenant might be a solo freelancer, a startup workspace, or an enterprise department—each with its own users, configuration, uploaded documents, AI tasks, and billing plan.

**Why Tenant Isolation is Non-Negotiable:**
- **Confidentiality**: Customer A must *never* read, query, retrieve in RAG, or infer Customer B's documents, prompts, or financial data.
- **Noisy-Neighbor Protection**: One tenant's runaway batch job must not exhaust quotas, database connections, or model budgets for other tenants.
- **Compliance & Contractual Trust**: Enterprise B2B contracts and privacy laws treat cross-tenant data leakage as a severe security breach.

### 4.2 Core Multi-Tenancy Concepts
1. **Single Database with Shared Tables (Pool Model)**: Every tenant-owned table has a `tenant_id` column. Lowest cost, easiest migrations, requires strict query scoping (`WHERE tenant_id = ?`) or PostgreSQL Row-Level Security (RLS).
2. **Separate Schema per Tenant (Bridge Model)**: One database cluster, but each tenant receives its own namespace/schema (`tenant_abc.documents`). Moderate isolation, harder schema migrations at 10,000+ tenants.
3. **Separate Database per Tenant (Silo Model)**: Dedicated database instance per tenant. Strongest physical isolation and custom backup/residency support, highest infrastructure cost and connection overhead.
4. **Tenant Identification**: Resolving who owns the incoming request via subdomain (`acme.app.com`), HTTP header (`X-Tenant-ID`), or verified JWT claim (`token.tenant_id` — preferred for security because users cannot spoof it).
5. **Tenant Context**: Thread-local / async context variable (`contextvars.ContextVar`) binding the active `tenant_id` for the duration of a request so repositories automatically enforce scoping.
6. **Tenant-Level Configuration**: Per-tenant settings stored as JSON/columns (e.g., allowed AI models, retention days, custom branding, webhook URL).
7. **Tenant-Specific Data Isolation**: Enforced at API, repository/ORM, storage path (`/tenants/{tenant_id}/`), and RAG vector filter (`metadata.tenant_id == current_tenant`) layers.
8. **Tenant-Level Usage Limits**: Enforcing request, token, seat, and storage caps per tenant rather than globally.

### 4.3 Comparison of the Three Multi-Tenancy Strategies
| Criterion | Shared DB, Shared Tables (`tenant_id`) | Shared DB, Separate Schema | Separate DB per Tenant |
| :--- | :--- | :--- | :--- |
| **Infrastructure Cost** | Lowest (high resource pooling) | Medium | Highest (dedicated DB overhead) |
| **Data Isolation** | Logical (query/RLS enforced) | Logical + schema namespace | Physical database isolation |
| **Schema Migrations** | Simple (run once across shared tables) | Moderate (loop over N schemas) | Complex (orchestrate N databases) |
| **Noisy Neighbor Risk** | Higher (needs rate/quota controls) | Medium | Lowest |
| **Onboarding Speed** | Instant (`INSERT` row) | Fast (`CREATE SCHEMA`) | Slower (provision DB + pool) |
| **Best Stage / Use Case** | Freemium, SMB, B2B SaaS at scale | Mid-market B2B with moderate tenant counts | Regulated Healthcare/FinTech Enterprise |
"""))

    # Chapter 4 Code Cell: Multi-Tenant SQLite Implementation + Cross-Tenant Block
    cells.append(('code', r'''"""
Chapter 4 Implementation: Multi-Tenant SaaS System in SQLite
Demonstrates TenantManager, tenant configuration, usage limits, tenant-scoped queries,
and blocking a cross-tenant data access attempt.
"""
import sqlite3
import json
import uuid
from typing import Dict, Any, List, Optional

class TenantIsolationError(PermissionError):
    """Raised when an operation attempts to access data outside the active tenant boundary."""

class TenantManager:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS ch4_tenants (
            tenant_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT UNIQUE NOT NULL,
            plan_tier TEXT NOT NULL,
            monthly_request_limit INTEGER NOT NULL,
            config_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
        );
        CREATE TABLE IF NOT EXISTS ch4_users (
            user_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            email TEXT NOT NULL,
            full_name TEXT NOT NULL,
            FOREIGN KEY (tenant_id) REFERENCES ch4_tenants(tenant_id)
        );
        CREATE TABLE IF NOT EXISTS ch4_records (
            record_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            title TEXT NOT NULL,
            secret_payload TEXT NOT NULL,
            FOREIGN KEY (tenant_id) REFERENCES ch4_tenants(tenant_id)
        );
        CREATE INDEX IF NOT EXISTS idx_ch4_records_tenant ON ch4_records(tenant_id);
        """)
        self.conn.commit()

    def register_tenant(self, name: str, slug: str, plan_tier: str, monthly_limit: int, config: Dict[str, Any]) -> str:
        tenant_id = f"ten_{uuid.uuid4().hex[:8]}"
        self.conn.execute(
            """INSERT INTO ch4_tenants (tenant_id, name, slug, plan_tier, monthly_request_limit, config_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (tenant_id, name, slug, plan_tier, monthly_limit, json.dumps(config))
        )
        self.conn.commit()
        return tenant_id

    def identify_tenant_by_slug(self, slug: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM ch4_tenants WHERE slug = ?", (slug,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json"))
        return d

    def add_user(self, tenant_id: str, email: str, full_name: str) -> str:
        user_id = f"usr_{uuid.uuid4().hex[:8]}"
        self.conn.execute(
            "INSERT INTO ch4_users (user_id, tenant_id, email, full_name) VALUES (?, ?, ?, ?)",
            (user_id, tenant_id, email, full_name)
        )
        self.conn.commit()
        return user_id

    def create_record(self, active_tenant_id: str, title: str, secret_payload: str) -> str:
        record_id = f"rec_{uuid.uuid4().hex[:8]}"
        self.conn.execute(
            "INSERT INTO ch4_records (record_id, tenant_id, title, secret_payload) VALUES (?, ?, ?, ?)",
            (record_id, active_tenant_id, title, secret_payload)
        )
        self.conn.commit()
        return record_id

    def list_records_scoped(self, active_tenant_id: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT record_id, tenant_id, title, secret_payload FROM ch4_records WHERE tenant_id = ?",
            (active_tenant_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_record_strict(self, active_tenant_id: str, record_id: str) -> Dict[str, Any]:
        # First check existence vs ownership safely without leaking foreign content
        row = self.conn.execute(
            "SELECT record_id, tenant_id, title, secret_payload FROM ch4_records WHERE record_id = ?",
            (record_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Record {record_id} not found.")
        if row["tenant_id"] != active_tenant_id:
            raise TenantIsolationError(
                f"SECURITY BLOCK: Active tenant '{active_tenant_id}' attempted cross-tenant access to record '{record_id}' owned by '{row['tenant_id']}'."
            )
        return dict(row)

# Execute Multi-Tenant Demo
ch4_conn = sqlite3.connect(":memory:")
tm = TenantManager(ch4_conn)

t_free = tm.register_tenant("Free Plan Customer", "free-co", "Free", 100, {"model": "fast-mini", "rag_enabled": False})
t_pro = tm.register_tenant("Professional Plan Customer", "pro-analytics", "Professional", 5000, {"model": "balanced-pro", "rag_enabled": True})
t_biz = tm.register_tenant("Business Plan Customer", "biz-enterprise", "Business", 50000, {"model": "flagship-plus", "rag_enabled": True, "sso": True})

u_free = tm.add_user(t_free, "founder@freeco.test", "Ayesha Khan")
u_pro = tm.add_user(t_pro, "lead@proanalytics.test", "Bilal Ahmed")
u_biz = tm.add_user(t_biz, "ciso@bizent.test", "Sara Malik")

rec_free = tm.create_record(t_free, "Free Pitch Notes", "Draft public launch notes")
rec_pro = tm.create_record(t_pro, "Pro Q4 Forecast", "Confidential revenue model: $1.2M ARR target")
rec_biz = tm.create_record(t_biz, "Biz M&A Memo", "Top-secret acquisition valuation")

identified = tm.identify_tenant_by_slug("pro-analytics")
print("Identified Tenant Context:", identified["name"], "| Plan:", identified["plan_tier"], "| Limit:", identified["monthly_request_limit"], "| Config:", identified["config"])
print(f"Scoped Records for Pro Tenant ({t_pro}):", tm.list_records_scoped(t_pro))

# Critical Security Test: Free Tenant attempts to read Business Tenant's secret record
try:
    tm.get_record_strict(active_tenant_id=t_free, record_id=rec_biz)
except TenantIsolationError as exc:
    print("Cross-Tenant Access Test -> BLOCKED AS EXPECTED:")
    print(" ", exc)
'''))

    # Chapter 5 Markdown
    cells.append(('markdown', r"""---
## Chapter 5: Advanced User Management and Authentication

### 5.1 Authentication vs. Authorization
- **Authentication (AuthN)** answers *"Who are you?"* — verifying identity via passwords, MFA codes, OAuth tokens, or API keys.
- **Authorization (AuthZ)** answers *"What are you allowed to do?"* — enforcing Role-Based Access Control (RBAC) and Permission-Based Access Control (PBAC) inside the user's tenant.

### 5.2 Essential Identity & Access Lifecycle Concepts
- **User Registration & Account Verification**: Collect email, validate uniqueness within the platform/tenant, hash password, issue time-limited verification token before enabling sensitive actions.
- **Password Hashing & Verification**: Never store plaintext passwords or fast unsalted hashes (MD5/SHA-256). Use a slow, salted key-derivation function (`Argon2id`, `bcrypt`, or `PBKDF2-HMAC-SHA256` with high iterations) and verify with constant-time comparison (`hmac.compare_digest`).
- **Login, Logout & Session Management**: Upon login, create a server-side session record (revocable on logout/suspension) or short-lived token pair.
- **Access Tokens vs. Refresh Tokens**:
  - *Access Token*: Short-lived (5–15 minutes) credential sent in `Authorization: Bearer <token>`.
  - *Refresh Token*: Longer-lived (7–30 days), stored securely (e.g., `HttpOnly`, `Secure`, `SameSite` cookie), rotated on use, and revocable in the DB.
- **JWT Concepts**: JSON Web Tokens consist of `Header.Payload.Signature` (Base64URL encoded + HMAC/RSA signature). Remember: standard JWT payloads are **signed, not encrypted**—never put secrets or raw passwords inside a JWT.
- **OAuth 2.0 & OpenID Connect (OIDC)**:
  - *OAuth 2.0* is an **authorization delegation** protocol (allowing an app to access Google Drive via scoped tokens).
  - *OIDC* adds an **identity layer** (`id_token`) on top of OAuth 2.0 for "Sign in with Google / Microsoft / Okta" SSO.
- **RBAC & PBAC**: Users hold **Roles** (`Super Admin`, `Tenant Admin`, `Manager`, `Standard User`, `Read-Only User`), and each role maps to granular **Permissions** (`doc:read`, `doc:write`, `billing:manage`, `admin:audit`).
- **Multi-Factor Authentication (MFA)**: Requires something you know (password) + something you have (TOTP authenticator code or WebAuthn passkey).
- **Password Reset & Account Suspension**: Password resets use single-use, short-expiry cryptographically random tokens. Account suspension immediately revokes active sessions and blocks token refresh.

> [!WARNING]
> **Production Security Notice**: The code below is an **educational local implementation** using Python's standard library (`hashlib.pbkdf2_hmac`, `hmac`, `secrets`) so it runs offline with zero external dependencies. In production commercial SaaS, you **must** use battle-tested libraries (`argon2-cffi`/`bcrypt`, `PyJWT` or OIDC providers like Auth0/Clerk/Keycloak) exclusively over **HTTPS/TLS**, with `HttpOnly` cookies, rate limiting, and formal security reviews.
"""))

    # Chapter 5 Code Cell: UserManager, AuthenticationManager, SessionManager, RoleManager, PermissionManager
    cells.append(('code', r'''"""
Chapter 5 Implementation: Educational Authentication & RBAC System
Implements UserManager, RoleManager, PermissionManager, SessionManager, and AuthenticationManager
using standard-library PBKDF2-HMAC-SHA256, constant-time verification, and signed tokens.
"""
import hashlib
import hmac
import secrets
import base64
import json
import time
from typing import Dict, Set, Optional, Tuple, Any, List

class AuthenticationError(Exception):
    pass

class AuthorizationError(PermissionError):
    pass

class PermissionManager:
    def __init__(self):
        self.permissions: Dict[str, str] = {}

    def register_permission(self, perm_code: str, description: str):
        self.permissions[perm_code] = description

    def exists(self, perm_code: str) -> bool:
        return perm_code in self.permissions

class RoleManager:
    def __init__(self, perm_manager: PermissionManager):
        self.perm_manager = perm_manager
        self.role_permissions: Dict[str, Set[str]] = {}

    def define_role(self, role_name: str, perms: List[str]):
        for p in perms:
            if not self.perm_manager.exists(p):
                raise ValueError(f"Unknown permission: {p}")
        self.role_permissions[role_name] = set(perms)

    def get_permissions(self, role_name: str) -> Set[str]:
        return self.role_permissions.get(role_name, set())

    def has_permission(self, role_name: str, perm_code: str) -> bool:
        return perm_code in self.get_permissions(role_name)

class UserManager:
    ITERATIONS = 120_000

    def __init__(self):
        self.users: Dict[str, Dict[str, Any]] = {}
        self.email_index: Dict[str, str] = {}

    @classmethod
    def hash_password(cls, password: str) -> str:
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters long.")
        salt = secrets.token_bytes(16)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, cls.ITERATIONS)
        return f"pbkdf2_sha256${cls.ITERATIONS}${salt.hex()}${dk.hex()}"

    @classmethod
    def verify_password(cls, password: str, stored_hash: str) -> bool:
        try:
            algo, iter_str, salt_hex, hash_hex = stored_hash.split("$")
            if algo != "pbkdf2_sha256":
                return False
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(hash_hex)
            computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iter_str))
            return hmac.compare_digest(computed, expected)
        except Exception:
            return False

    def register_user(self, tenant_id: str, email: str, password: str, role: str) -> Dict[str, Any]:
        norm_email = email.strip().lower()
        if norm_email in self.email_index:
            raise ValueError(f"Email already registered: {norm_email}")
        user_id = f"usr_{secrets.token_hex(4)}"
        user_record = {
            "user_id": user_id,
            "tenant_id": tenant_id,
            "email": norm_email,
            "password_hash": self.hash_password(password),
            "role": role,
            "is_verified": True,
            "is_suspended": False,
            "mfa_secret": secrets.token_hex(8),
        }
        self.users[user_id] = user_record
        self.email_index[norm_email] = user_id
        return {k: v for k, v in user_record.items() if k not in ("password_hash", "mfa_secret")}

    def suspend_user(self, user_id: str):
        self.users[user_id]["is_suspended"] = True

class SessionManager:
    def __init__(self, signing_secret: str):
        self.signing_secret = signing_secret.encode("utf-8")
        self.active_sessions: Dict[str, Dict[str, Any]] = {}
        self.refresh_tokens: Dict[str, str] = {}

    def _sign_token(self, payload: Dict[str, Any]) -> str:
        header_b64 = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).decode().rstrip("=")
        payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
        signing_input = f"{header_b64}.{payload_b64}".encode()
        sig = hmac.new(self.signing_secret, signing_input, hashlib.sha256).digest()
        sig_b64 = base64.urlsafe_b64encode(sig).decode().rstrip("=")
        return f"{header_b64}.{payload_b64}.{sig_b64}"

    def create_session(self, user: Dict[str, Any], ttl_seconds: int = 900) -> Dict[str, str]:
        session_id = f"sess_{secrets.token_hex(6)}"
        now = int(time.time())
        payload = {
            "sub": user["user_id"],
            "tid": user["tenant_id"],
            "role": user["role"],
            "sid": session_id,
            "iat": now,
            "exp": now + ttl_seconds,
        }
        access_token = self._sign_token(payload)
        refresh_token = f"rt_{secrets.token_hex(16)}"
        self.active_sessions[session_id] = {"user_id": user["user_id"], "revoked": False, "exp": now + ttl_seconds}
        self.refresh_tokens[refresh_token] = session_id
        return {"session_id": session_id, "access_token": access_token, "refresh_token": refresh_token}

    def verify_access_token(self, token: str) -> Dict[str, Any]:
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthenticationError("Malformed token.")
        header_b64, payload_b64, sig_b64 = parts
        expected_sig = hmac.new(self.signing_secret, f"{header_b64}.{payload_b64}".encode(), hashlib.sha256).digest()
        expected_b64 = base64.urlsafe_b64encode(expected_sig).decode().rstrip("=")
        if not hmac.compare_digest(sig_b64, expected_b64):
            raise AuthenticationError("Invalid token signature.")
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode())
        sess = self.active_sessions.get(payload.get("sid"))
        if not sess or sess["revoked"]:
            raise AuthenticationError("Session revoked or unknown.")
        if int(time.time()) > payload["exp"]:
            raise AuthenticationError("Access token expired.")
        return payload

    def logout(self, session_id: str):
        if session_id in self.active_sessions:
            self.active_sessions[session_id]["revoked"] = True

class AuthenticationManager:
    def __init__(self, user_mgr: UserManager, session_mgr: SessionManager, role_mgr: RoleManager):
        self.user_mgr = user_mgr
        self.session_mgr = session_mgr
        self.role_mgr = role_mgr

    def login(self, email: str, password: str) -> Dict[str, str]:
        uid = self.user_mgr.email_index.get(email.strip().lower())
        if not uid:
            raise AuthenticationError("Invalid email or password.")
        user = self.user_mgr.users[uid]
        if user["is_suspended"]:
            raise AuthenticationError("Account is suspended.")
        if not self.user_mgr.verify_password(password, user["password_hash"]):
            raise AuthenticationError("Invalid email or password.")
        return self.session_mgr.create_session(user)

    def authorize(self, token: str, required_permission: str) -> Dict[str, Any]:
        claims = self.session_mgr.verify_access_token(token)
        if not self.role_mgr.has_permission(claims["role"], required_permission):
            raise AuthorizationError(f"Role '{claims['role']}' lacks permission '{required_permission}'.")
        return claims

# Setup Permissions & 5 Roles
perm_mgr = PermissionManager()
for code, desc in [
    ("platform:admin", "Manage entire SaaS platform"),
    ("tenant:manage", "Manage tenant users and settings"),
    ("billing:manage", "Manage subscriptions and invoices"),
    ("ai:execute", "Run AI inference and document tasks"),
    ("doc:read", "View tenant documents and reports"),
]:
    perm_mgr.register_permission(code, desc)

role_mgr = RoleManager(perm_mgr)
role_mgr.define_role("Super Admin", ["platform:admin", "tenant:manage", "billing:manage", "ai:execute", "doc:read"])
role_mgr.define_role("Tenant Admin", ["tenant:manage", "billing:manage", "ai:execute", "doc:read"])
role_mgr.define_role("Manager", ["tenant:manage", "ai:execute", "doc:read"])
role_mgr.define_role("Standard User", ["ai:execute", "doc:read"])
role_mgr.define_role("Read-Only User", ["doc:read"])

user_mgr = UserManager()
sess_mgr = SessionManager(signing_secret="edu-demo-secret-key-change-in-prod")
auth_mgr = AuthenticationManager(user_mgr, sess_mgr, role_mgr)

admin_u = user_mgr.register_user("ten_pro_01", "admin@pro.test", "StrongPass!99", "Tenant Admin")
ro_u = user_mgr.register_user("ten_pro_01", "viewer@pro.test", "ViewerPass!88", "Read-Only User")

admin_tokens = auth_mgr.login("admin@pro.test", "StrongPass!99")
ro_tokens = auth_mgr.login("viewer@pro.test", "ViewerPass!88")

print("Tenant Admin authorized for billing:manage ->", auth_mgr.authorize(admin_tokens["access_token"], "billing:manage")["role"])
print("Read-Only User authorized for doc:read    ->", auth_mgr.authorize(ro_tokens["access_token"], "doc:read")["role"])

try:
    auth_mgr.authorize(ro_tokens["access_token"], "ai:execute")
except AuthorizationError as err:
    print("Read-Only User ai:execute check -> BLOCKED:", err)

sess_mgr.logout(admin_tokens["session_id"])
try:
    auth_mgr.authorize(admin_tokens["access_token"], "doc:read")
except AuthenticationError as err:
    print("Post-Logout Token Check -> BLOCKED:", err)
'''))

    # Chapter 6 Markdown
    cells.append(('markdown', r"""---
## Chapter 6: SaaS Database Architecture

### 6.1 Core Relational Design Principles for Multi-Tenant AI SaaS
A well-engineered SaaS database balances **data integrity**, **query performance**, **tenant isolation**, and **auditability**:

1. **Database Normalization (3NF)**: Eliminate duplicate tenant or plan metadata across rows; store `subscription_plans` separately from `subscriptions` and `invoices`.
2. **Primary & Foreign Keys**: Use immutable unique identifiers (UUIDs or prefixed IDs) as Primary Keys (`PK`), and enforce referential integrity via `FOREIGN KEY` constraints (`PRAGMA foreign_keys = ON` in SQLite).
3. **Composite Indexes**: Multi-tenant queries almost always filter by `tenant_id` first (e.g., `CREATE INDEX idx_tasks_tenant_created ON ai_tasks(tenant_id, created_at)`). Putting `tenant_id` as the leading column ensures index seeks stay confined to one tenant's slice.
4. **Unique Constraints**: Scope uniqueness appropriately—e.g., `UNIQUE(tenant_id, email)` if users can belong to separate tenant workspaces, or globally unique `email` + `UNIQUE(tenant_id, slug)`.
5. **Transactions (ACID)**: Multi-step operations (e.g., recording a payment + activating a subscription + writing an audit log) must succeed or roll back atomically.
6. **Tenant Isolation**: Every tenant-owned table includes `tenant_id NOT NULL` and repository methods require `tenant_id` as a mandatory parameter.
7. **Soft Deletion & Data Retention**: Use `deleted_at` timestamps on tenants/documents for safe recovery and audit trails, paired with scheduled retention sweeps (and hard-delete workflows for GDPR erasure requests).
8. **Database Migrations & Connection Pooling**: Use versioned migrations (e.g., Alembic in Python) rather than manual `ALTER TABLE` commands, and connection pools (`PgBouncer` / SQLAlchemy pools) so hundreds of API workers do not exhaust DB sockets.

### 6.2 Adapting This SQLite Schema to Production PostgreSQL
| Feature | Local Educational SQLite | Production PostgreSQL |
| :--- | :--- | :--- |
| **Tenant Isolation** | Repository-level `WHERE tenant_id = ?` | Repository scoping **+** PostgreSQL **Row-Level Security (RLS)** policies (`CREATE POLICY tenant_isolation`) |
| **JSON Payloads** | `TEXT` storing JSON strings | Native indexed `JSONB` columns with GIN indexes |
| **Concurrency** | Single-writer file lock (WAL mode helps) | MVCC row-level locking + `SELECT ... FOR UPDATE` |
| **Connection Pooling** | Direct connection | `PgBouncer` + asyncpg / SQLAlchemy pool |
| **Migrations** | `CREATE TABLE IF NOT EXISTS` | Versioned `alembic` migrations with zero-downtime lock checks |
"""))

    # Chapter 6 Code Cell: Full 16-Table Schema, Repositories, and Transaction Rollback Demo
    cells.append(('code', r'''"""
Chapter 6 Implementation: 16-Table Multi-Tenant SaaS Database Schema,
Reusable Repository Pattern, and ACID Transaction Rollback Demonstration.
"""
import sqlite3
import uuid
import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

SAAS_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS tenants (
    tenant_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    slug TEXT UNIQUE NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    deleted_at TEXT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);

CREATE TABLE IF NOT EXISTS roles (
    role_id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS permissions (
    permission_id TEXT PRIMARY KEY,
    code TEXT UNIQUE NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_roles (
    user_id TEXT NOT NULL,
    role_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    PRIMARY KEY (user_id, role_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (role_id) REFERENCES roles(role_id),
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);

CREATE TABLE IF NOT EXISTS subscription_plans (
    plan_id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    monthly_price_usd REAL NOT NULL,
    monthly_request_limit INTEGER NOT NULL,
    monthly_token_limit INTEGER NOT NULL,
    storage_mb_limit INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions (
    subscription_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    status TEXT NOT NULL,
    current_period_start TEXT NOT NULL,
    current_period_end TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id),
    FOREIGN KEY (plan_id) REFERENCES subscription_plans(plan_id)
);

CREATE TABLE IF NOT EXISTS invoices (
    invoice_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    subscription_id TEXT NOT NULL,
    invoice_number TEXT UNIQUE NOT NULL,
    subtotal_usd REAL NOT NULL,
    discount_usd REAL NOT NULL DEFAULT 0.0,
    tax_usd REAL NOT NULL DEFAULT 0.0,
    total_usd REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id),
    FOREIGN KEY (subscription_id) REFERENCES subscriptions(subscription_id)
);

CREATE TABLE IF NOT EXISTS payments (
    payment_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    invoice_id TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    status TEXT NOT NULL,
    idempotency_key TEXT UNIQUE NOT NULL,
    provider_ref TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id),
    FOREIGN KEY (invoice_id) REFERENCES invoices(invoice_id)
);

CREATE TABLE IF NOT EXISTS usage_records (
    usage_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    billing_month TEXT NOT NULL,
    requests_count INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS api_keys (
    api_key_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT UNIQUE NOT NULL,
    is_revoked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);

CREATE TABLE IF NOT EXISTS ai_tasks (
    task_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS ai_task_results (
    result_id TEXT PRIMARY KEY,
    task_id TEXT UNIQUE NOT NULL,
    tenant_id TEXT NOT NULL,
    output_summary TEXT NOT NULL,
    tokens_used INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES ai_tasks(task_id),
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);

CREATE TABLE IF NOT EXISTS uploaded_documents (
    document_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    deleted_at TEXT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS audit_logs (
    log_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    actor_user_id TEXT,
    action TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- Composite Indexes for Tenant-Scoped Queries
CREATE INDEX IF NOT EXISTS idx_users_tenant ON users(tenant_id, email);
CREATE INDEX IF NOT EXISTS idx_subs_tenant_status ON subscriptions(tenant_id, status);
CREATE INDEX IF NOT EXISTS idx_usage_tenant_month ON usage_records(tenant_id, billing_month);
CREATE INDEX IF NOT EXISTS idx_tasks_tenant_created ON ai_tasks(tenant_id, created_at);
CREATE INDEX IF NOT EXISTS idx_docs_tenant_active ON uploaded_documents(tenant_id, deleted_at);
CREATE INDEX IF NOT EXISTS idx_audit_tenant_created ON audit_logs(tenant_id, created_at);
"""

class TenantScopedRepository:
    """Reusable base repository enforcing mandatory tenant_id scoping."""
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row

    def now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

class TaskRepository(TenantScopedRepository):
    def create_task_with_result(self, tenant_id: str, user_id: str, task_type: str, summary: str, tokens: int, simulate_failure: bool = False) -> str:
        task_id = f"tsk_{uuid.uuid4().hex[:8]}"
        result_id = f"res_{uuid.uuid4().hex[:8]}"
        now = self.now_iso()
        try:
            with self.conn:  # SQLite ACID transaction context (commits on exit, rolls back on exception)
                self.conn.execute(
                    "INSERT INTO ai_tasks (task_id, tenant_id, user_id, task_type, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (task_id, tenant_id, user_id, task_type, "completed", now)
                )
                if simulate_failure:
                    raise RuntimeError("Simulated DB constraint/network failure before result insert!")
                self.conn.execute(
                    "INSERT INTO ai_task_results (result_id, task_id, tenant_id, output_summary, tokens_used, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (result_id, task_id, tenant_id, summary, tokens, now)
                )
            return task_id
        except Exception:
            raise

    def list_tasks(self, tenant_id: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT t.task_id, t.tenant_id, t.task_type, t.status, r.tokens_used
               FROM ai_tasks t LEFT JOIN ai_task_results r ON t.task_id = r.task_id
               WHERE t.tenant_id = ?""",
            (tenant_id,)
        ).fetchall()
        return [dict(r) for r in rows]

ch6_conn = sqlite3.connect(":memory:")
ch6_conn.executescript(SAAS_SCHEMA_SQL)

# Verify all 16 tables exist
tables = [r[0] for r in ch6_conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
print(f"Created {len(tables)} SaaS Database Tables:", tables)

# Seed 1 tenant & 1 user to test transaction commit + rollback
now = datetime.now(timezone.utc).isoformat()
ch6_conn.execute("INSERT INTO tenants VALUES ('ten_01', 'Alpha Corp', 'alpha', 'active', NULL, ?)", (now,))
ch6_conn.execute("INSERT INTO users VALUES ('usr_01', 'ten_01', 'dev@alpha.test', 'hash', 'Dev User', 1, ?)", (now,))
ch6_conn.commit()

repo = TaskRepository(ch6_conn)
ok_task = repo.create_task_with_result("ten_01", "usr_01", "doc_summary", "Executive summary generated.", 420)
print("Committed Task ID:", ok_task)

try:
    repo.create_task_with_result("ten_01", "usr_01", "doc_summary", "Should roll back", 999, simulate_failure=True)
except RuntimeError as e:
    print("Rollback Triggered:", e)

print("Tasks persisted in DB (should contain only 1 committed task):", repo.list_tasks("ten_01"))
'''))

    return cells
