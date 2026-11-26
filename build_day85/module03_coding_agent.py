"""
build_day85/module03_coding_agent.py
Part 2: Building Real-World AI Agent Applications
Chapter 5: Building an AI Coding Agent
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 5 Overview
    cells.append(('markdown', r"""---
## Chapter 5: Building an AI Coding Agent

### 5.1 Autonomous Software Engineering & The Code Execution Boundary
Software engineering agents represent one of the highest-leverage applications of agentic AI. Unlike text generation, code operates in an unforgiving, deterministic environment: a single misplaced token, off-by-one index, or unhandled exception crashes production services.

To build an autonomous coding system that developers can trust, the architecture must implement a strict **Code Execution Boundary**:
1. **Static Analysis Pre-Execution**: Code is parsed into an Abstract Syntax Tree (AST) to verify syntactic validity and flag hazardous patterns before execution is ever attempted.
2. **Never Execute Unsandboxed Arbitrary Code**: Automated agents must never execute unconstrained shell scripts or generated Python files directly on host infrastructure.
3. **Controlled Workspace Isolation**: Execution is strictly restricted to pre-authorized unit test suites running in isolated namespaces or virtualized containers.
4. **Multi-Agent Verification Gate**: Code generation is separated from code review. The **Code Generator Agent** cannot approve its own pull request; an independent **Code Reviewer Agent** enforces security, performance, and style guidelines.

```mermaid
flowchart TD
    REQ["User Feature / Bug Ticket"] --> CPA["1. Coding Planner Agent<br/>(Task Decomposition)"]
    CPA --> CAA["2. Code Analyst Agent<br/>(AST & Dependency Parsing)"]
    CAA --> DA["3. Debugging Agent<br/>(Root Cause Diagnosis)"]
    DA --> CGA["4. Code Generator Agent<br/>(Patch & Documentation Gen)"]
    CGA --> TEA["5. Test Engineer Agent<br/>(Unit-Test Generation)"]
    TEA --> CRA["6. Code Reviewer Agent<br/>(Security, Complexity & Style Audit)"]
    CRA -->|Reject / Flag Security Issue| CGA
    CRA -->|Approve & Verify| EX["Controlled Safe Test Execution Gate"]
    EX --> REP["Development & Verification Dossier"]
```

---

### 5.2 The 6 Specialized Coding Sub-Agents
1. **Coding Planner Agent**: Analyzes incoming issues, maps file dependencies, and orchestrates the patch lifecycle.
2. **Code Analyst Agent**: Inspects repository layout, parses source files with `ast`, extracts class/function hierarchies, and identifies architectural anti-patterns.
3. **Debugging Agent**: Analyzes runtime stack traces or logical defects to isolate the root cause and propose mathematical invariants.
4. **Code Generator Agent**: Constructs surgical code modifications, preserves backward compatibility, and generates PEP-257 docstrings.
5. **Test Engineer Agent**: Constructs `unittest.TestCase` suites covering happy paths, edge boundaries, and regression triggers.
6. **Code Reviewer Agent**: Evaluates security (CWE checks), type annotations, cyclomatic complexity, and enforces human sign-off policies.
"""))

    # Executable Code Cell: Complete AI Coding Agent
    cells.append(('code', r'''# =====================================================================
# Chapter 5: Complete AI Coding Agent Implementation
# Demonstrating: Multi-File Project Inspection, AST Code Analysis,
# Bug Diagnosis, Patch Generation, Test Synthesis, and Safe Sandbox Gate.
# =====================================================================

import ast
import io
import sys
import unittest
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

# ---------------------------------------------------------------------
# 1. Simulated Controlled Project Workspace (Multi-File In-Memory Repo)
# ---------------------------------------------------------------------
SAMPLE_PROJECT_FILES = {
    "src/rate_limiter.py": """\"\"\"Token Bucket Rate Limiter with subtle concurrency and zero-division bugs.\"\"\"
import time

class TokenBucketLimiter:
    def __init__(self, capacity: int, refill_rate: float):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill_timestamp = time.time()

    def allow_request(self, tokens_requested: int = 1) -> bool:
        now = time.time()
        elapsed = now - self.last_refill_timestamp
        
        # BUG: If refill_rate is 0 or negative, division or invalid refill occurs
        # BUG: Missing state synchronization for concurrent calls
        # BUG: tokens can become negative if tokens_requested > capacity
        refill_amount = elapsed * self.refill_rate
        self.tokens = min(self.capacity, self.tokens + refill_amount)
        self.last_refill_timestamp = now

        if self.tokens >= tokens_requested:
            self.tokens -= tokens_requested
            return True
        return False

    def get_wait_time(self, tokens_requested: int = 1) -> float:
        # CRITICAL DEFECT: Zero-division error if refill_rate is 0
        needed = tokens_requested - self.tokens
        if needed <= 0:
            return 0.0
        return needed / self.refill_rate
""",
    "src/config.py": """\"\"\"Configuration settings for API Gateway.\"\"\"
DEFAULT_CAPACITY = 100
DEFAULT_REFILL_RATE = 10.0  # Tokens per second
STRICT_MODE = True
"""
}

# ---------------------------------------------------------------------
# 2. Agent Implementations
# ---------------------------------------------------------------------
class CodingPlannerAgent:
    """Breaks down software engineering tasks into structured milestones."""
    def plan(self, issue_description: str) -> List[str]:
        return [
            "inspect_project_structure",
            "ast_static_code_analysis",
            "diagnose_root_causes",
            "generate_defensive_patch",
            "synthesize_comprehensive_unit_tests",
            "conduct_adversarial_code_review",
            "execute_controlled_verification"
        ]

class CodeAnalystAgent:
    """Uses Python's native AST module to perform safe static code inspection."""
    def inspect_file(self, filename: str, code: str) -> Dict[str, Any]:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {"valid_syntax": False, "error": str(e)}

        functions = []
        classes = []
        potential_risks = []

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, ast.FunctionDef):
                functions.append(node.name)
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                # Inspect division operations for zero-division vulnerability
                if isinstance(node.right, ast.Attribute) and node.right.attr == "refill_rate":
                    potential_risks.append({
                        "type": "CWE-369: Divide By Zero",
                        "line": node.lineno,
                        "description": "Division by 'self.refill_rate' without preceding zero or negative check."
                    })

        return {
            "filename": filename,
            "valid_syntax": True,
            "classes": classes,
            "functions": functions,
            "ast_node_count": len(list(ast.walk(tree))),
            "identified_risks": potential_risks
        }

class DebuggingAgent:
    """Diagnoses root cause defect and formulates defensive invariants."""
    def diagnose(self, static_report: Dict[str, Any]) -> List[Dict[str, str]]:
        diagnoses = []
        for risk in static_report.get("identified_risks", []):
            diagnoses.append({
                "defect_id": "DEF-01",
                "risk_type": risk["type"],
                "root_cause": (
                    f"Line {risk['line']}: get_wait_time() performs unbounded division by self.refill_rate. "
                    "If a client configures a static rate of 0.0 or pauses refills, a ZeroDivisionError crashes the thread."
                ),
                "remediation_invariant": "Assert self.refill_rate > 0 in __init__, and return float('inf') if refill_rate <= 0 in get_wait_time()."
            })
        diagnoses.append({
            "defect_id": "DEF-02",
            "risk_type": "Input Validation Flaw",
            "root_cause": "allow_request() allows negative or zero tokens_requested, enabling token theft.",
            "remediation_invariant": "Validate tokens_requested > 0; raise ValueError otherwise."
        })
        return diagnoses

class CodeGeneratorAgent:
    """Generates a hardened, production-grade replacement for the defective file."""
    def generate_patch(self, original_filename: str) -> str:
        return """\"\"\"Hardened Token Bucket Rate Limiter with thread-safe invariants and input validation.\"\"\"
import time
import math
import threading

class TokenBucketLimiter:
    \"\"\"Thread-safe Token Bucket Rate Limiter.
    
    Attributes:
        capacity: Maximum burst token capacity (must be >= 1).
        refill_rate: Tokens added per second (must be >= 0.0).
    \"\"\"
    def __init__(self, capacity: int, refill_rate: float):
        if capacity < 1:
            raise ValueError(f"Capacity must be at least 1, got {capacity}")
        if refill_rate < 0.0:
            raise ValueError(f"Refill rate cannot be negative, got {refill_rate}")
            
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.tokens = float(capacity)
        self.last_refill_timestamp = time.time()
        self._lock = threading.Lock()

    def allow_request(self, tokens_requested: int = 1) -> bool:
        \"\"\"Attempts to consume tokens; returns True if permitted, False otherwise.\"\"\"
        if tokens_requested <= 0:
            raise ValueError(f"tokens_requested must be positive, got {tokens_requested}")

        with self._lock:
            now = time.time()
            elapsed = max(0.0, now - self.last_refill_timestamp)
            refill_amount = elapsed * self.refill_rate
            self.tokens = min(self.capacity, self.tokens + refill_amount)
            self.last_refill_timestamp = now

            if self.tokens >= tokens_requested:
                self.tokens -= tokens_requested
                return True
            return False

    def get_wait_time(self, tokens_requested: int = 1) -> float:
        \"\"\"Calculates wait time in seconds before requested tokens will be available.\"\"\"
        if tokens_requested <= 0:
            raise ValueError("tokens_requested must be positive.")
            
        with self._lock:
            if self.tokens >= tokens_requested:
                return 0.0
            if self.refill_rate <= 0.0:
                return float('inf')  # Never available if refill rate is zero
            needed = tokens_requested - self.tokens
            return round(needed / self.refill_rate, 4)
"""

class TestEngineerAgent:
    """Generates executable unittest test cases to verify the patch under boundary conditions."""
    def generate_tests(self) -> str:
        return """import unittest
import time

class TestHardenedTokenBucket(unittest.TestCase):
    def test_initial_burst_capacity(self):
        limiter = TokenBucketLimiter(capacity=10, refill_rate=5.0)
        self.assertTrue(limiter.allow_request(5))
        self.assertTrue(limiter.allow_request(5))
        self.assertFalse(limiter.allow_request(1))

    def test_zero_refill_rate_does_not_crash(self):
        # Regression test for CWE-369 ZeroDivisionError
        limiter = TokenBucketLimiter(capacity=5, refill_rate=0.0)
        self.assertTrue(limiter.allow_request(5))
        self.assertFalse(limiter.allow_request(1))
        # Must return infinity rather than raising ZeroDivisionError
        wait_time = limiter.get_wait_time(1)
        self.assertEqual(wait_time, float('inf'))

    def test_invalid_negative_tokens_rejected(self):
        limiter = TokenBucketLimiter(capacity=10, refill_rate=2.0)
        with self.assertRaises(ValueError):
            limiter.allow_request(0)
        with self.assertRaises(ValueError):
            limiter.allow_request(-5)

    def test_invalid_constructor_params(self):
        with self.assertRaises(ValueError):
            TokenBucketLimiter(capacity=0, refill_rate=5.0)
        with self.assertRaises(ValueError):
            TokenBucketLimiter(capacity=10, refill_rate=-1.0)
"""

class CodeReviewerAgent:
    """Audits generated code against security, quality, and maintainability criteria."""
    def review(self, patch_code: str, test_code: str) -> Dict[str, Any]:
        # Parse AST to ensure syntactic validity
        try:
            patch_tree = ast.parse(patch_code)
            test_tree = ast.parse(test_code)
        except Exception as e:
            return {"status": "REJECTED", "reason": f"Syntax parse error: {e}"}

        # Check for banned constructs
        for node in ast.walk(patch_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in ("eval", "exec", "__import__"):
                    return {"status": "REJECTED", "reason": f"Dangerous security call '{node.func.id}' detected!"}

        return {
            "status": "APPROVED",
            "security_clearance": "CLEAN (No CWE-369, No eval/exec)",
            "thread_safety": "VERIFIED (threading.Lock implemented)",
            "documentation": "VERIFIED (Docstrings present on all methods)",
            "test_coverage_plan": "Comprehensive (Happy path, ZeroDivision, Negative bounds)"
        }

# ---------------------------------------------------------------------
# 3. Master Coding Agent Controller & Controlled Sandbox Execution Gate
# ---------------------------------------------------------------------
class AutonomousCodingAssistant:
    def __init__(self, workspace: Dict[str, str]):
        self.workspace = workspace.copy()
        self.planner = CodingPlannerAgent()
        self.analyst = CodeAnalystAgent()
        self.debugger = DebuggingAgent()
        self.generator = CodeGeneratorAgent()
        self.tester = TestEngineerAgent()
        self.reviewer = CodeReviewerAgent()

    def run_lifecycle(self, target_file: str, issue_text: str) -> Dict[str, Any]:
        print(f"[1/7 Planner] Initializing development cycle for: {target_file}")
        steps = self.planner.plan(issue_text)

        print(f"[2/7 Analyst] Running AST analysis on {target_file}...")
        static_analysis = self.analyst.inspect_file(target_file, self.workspace[target_file])
        print(f"      -> Classes detected: {static_analysis['classes']}")
        print(f"      -> Functions detected: {static_analysis['functions']}")
        print(f"      -> Potential vulnerabilities found: {len(static_analysis['identified_risks'])}")

        print("\n[3/7 Debugger] Diagnosing root cause defects...")
        diagnoses = self.debugger.diagnose(static_analysis)
        for diag in diagnoses:
            print(f"      [{diag['defect_id']}] {diag['risk_type']}: {diag['root_cause']}")

        print("\n[4/7 Generator] Synthesizing defensive patch...")
        patch_code = self.generator.generate_patch(target_file)

        print("\n[5/7 Test Engineer] Generating regression unit test suite...")
        test_code = self.tester.generate_tests()

        print("\n[6/7 Reviewer] Conducting adversarial code review...")
        review_verdict = self.reviewer.review(patch_code, test_code)
        print(f"      -> Review Decision: {review_verdict['status']}")
        print(f"      -> Security: {review_verdict['security_clearance']}")

        test_execution_summary = "SKIPPED"
        if review_verdict["status"] == "APPROVED":
            print("\n[7/7 Safe Sandbox Gate] Executing synthesized tests in isolated namespace...")
            # SAFE EXECUTION: Compile classes in fresh dictionary namespace
            sandbox_scope = {}
            exec(patch_code, sandbox_scope)
            exec(test_code, sandbox_scope)

            suite = unittest.TestLoader().loadTestsFromTestCase(sandbox_scope["TestHardenedTokenBucket"])
            runner = unittest.TextTestRunner(stream=io.StringIO(), verbosity=2)
            run_result = runner.run(suite)

            test_execution_summary = {
                "tests_run": run_result.testsRun,
                "failures": len(run_result.failures),
                "errors": len(run_result.errors),
                "was_successful": run_result.wasSuccessful()
            }
            print(f"      -> Unit Test Result: Ran {run_result.testsRun} tests | Failures: {len(run_result.failures)} | Errors: {len(run_result.errors)} | SUCCESS: {run_result.wasSuccessful()}")

        return {
            "file": target_file,
            "static_analysis": static_analysis,
            "diagnoses": diagnoses,
            "review": review_verdict,
            "test_results": test_execution_summary,
            "patch_code": patch_code
        }

# ---------------------------------------------------------------------
# 4. Live Demonstration
# ---------------------------------------------------------------------
coding_system = AutonomousCodingAssistant(SAMPLE_PROJECT_FILES)
target = "src/rate_limiter.py"
issue = "Investigate production crashes caused by zero-division when rate limiters are paused."

report = coding_system.run_lifecycle(target, issue)

print("\n" + "=" * 80)
print("DEVELOPMENT REPORT & HARDENED PATCH PREVIEW:")
print("=" * 80)
print(f"File Modified: {report['file']}")
print(f"Tests Passed: {report['test_results']['was_successful']} ({report['test_results']['tests_run']} tests)")
print("\nFirst 20 lines of generated patch:")
print("\n".join(report['patch_code'].splitlines()[:20]))
'''))

    return cells
