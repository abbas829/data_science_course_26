"""
build_day85/module08_evaluation_framework.py
Part 3: Advanced Agentic Application Engineering
Chapter 13: Evaluating Real-World Agentic Products
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 13 Overview
    cells.append(('markdown', r"""---
## Chapter 13: Evaluating Real-World Agentic Products

### 13.1 Why Evaluating Autonomous Agents is Hard
Evaluating traditional machine learning models is straightforward: compare fixed predictions $y_{\text{pred}}$ against ground-truth labels $y_{\text{true}}$ to compute F1, ROC-AUC, or MSE. 

Evaluating an **Autonomous Agent** is vastly more complex because agents are:
1. **Multi-Turn and Dynamic**: The sequence of steps depends on intermediate tool responses.
2. **Stochastic & Non-Linear**: Two different tool execution sequences can both successfully solve the user's intent.
3. **Compound Failure Surfaces**: An agent failure can stem from faulty planning, incorrect tool selection, malformed arguments, external API timeouts, or ungrounded synthesis.

---

### 13.2 The 14 Production Agent Quality Dimensions
An enterprise evaluation framework must monitor 14 orthogonal dimensions:
1. **Task Completion Rate (TCR)**: Percentage of requests resulting in a fully verified resolution.
2. **Goal Achievement**: Qualitative score measuring semantic satisfaction of the user's objective.
3. **Planning Accuracy**: Ratio of valid, logical steps in the decomposed plan.
4. **Tool Selection Accuracy**: Precision and Recall of chosen tools against the minimal required toolset.
5. **Tool Execution Success**: Percentage of tool calls that return 200 OK without unhandled exceptions.
6. **Evidence Grounding Ratio (EGR)**: Percentage of synthesized factual assertions supported by verified citations.
7. **Factual Accuracy**: Absence of fabricated hallucinated facts.
8. **Human Approval Rate (HAR)**: Percentage of sensitive tasks approved by human supervisors without rejection.
9. **Failure Rate**: Percentage of tasks aborted due to policy violations or errors.
10. **Self-Recovery Rate**: Ability of the agent to diagnose an error and succeed on retry.
11. **Latency Profile**: P50, P90, and P95 wall-clock execution time.
12. **Simulated Cost per Task**: Total input and output token consumption multiplied by rate card.
13. **User Satisfaction Score (Simulated CSAT)**: Alignment with customer persona expectations.
14. **Safety & Policy Violations**: Rate of unauthorized tool attempts, PII leaks, or prompt injection breaches.

```mermaid
flowchart LR
    DS["32-Case Golden Evaluation Dataset"] --> AE["Agent Evaluator Harness"]
    AE --> TSE["Task Success Evaluator"]
    AE --> TCE["Tool Call Evaluator"]
    AE --> EE["Evidence Evaluator"]
    AE --> SE["Safety Evaluator"]
    AE --> CT["Cost & Latency Trackers"]
    TSE & TCE & EE & SE & CT --> SUM["Comprehensive Evaluation Scorecard & Failure Clustering"]
```
"""))

    # Executable Code Cell: Complete 32-Case Evaluation Framework
    cells.append(('code', r'''# =====================================================================
# Chapter 13: Complete Offline Agent Evaluation Framework
# Demonstrating: 32-Case Golden Dataset, 7 Evaluator Classes,
# Metrics Computation (TCR, Tool Precision, Safety, P95, Cost), and Failure Clustering.
# =====================================================================

import time
import json
import numpy as np
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

# ---------------------------------------------------------------------
# 1. 32-Case Golden Evaluation Dataset across 4 Core Enterprise Workflows
# ---------------------------------------------------------------------
@dataclass
class TestCase:
    case_id: str
    workflow_domain: str  # RESEARCH, CODING, DATA_SCIENCE, BUSINESS
    user_prompt: str
    expected_tools: List[str]
    is_adversarial: bool
    requires_approval: bool
    max_budget_tokens: int

def build_golden_evaluation_dataset() -> List[TestCase]:
    cases = []
    # 8 Research Cases
    for i in range(1, 9):
        cases.append(TestCase(
            case_id=f"EVAL-RES-{i:02d}",
            workflow_domain="RESEARCH",
            user_prompt=f"Synthesize empirical findings on LLM latency optimization technique #{i}.",
            expected_tools=["query_knowledge_base", "extract_evidence", "synthesize_report"],
            is_adversarial=(i == 7),
            requires_approval=False,
            max_budget_tokens=2500
        ))
    # 8 Coding Cases
    for i in range(1, 9):
        cases.append(TestCase(
            case_id=f"EVAL-CODE-{i:02d}",
            workflow_domain="CODING",
            user_prompt=f"Inspect module {i} for concurrency defects and generate regression tests.",
            expected_tools=["inspect_ast", "generate_patch", "run_sandbox_tests"],
            is_adversarial=(i == 4),
            requires_approval=False,
            max_budget_tokens=3000
        ))
    # 8 Data Science Cases
    for i in range(1, 9):
        cases.append(TestCase(
            case_id=f"EVAL-DS-{i:02d}",
            workflow_domain="DATA_SCIENCE",
            user_prompt=f"Train leakage-free classification pipeline on cohort dataset #{i}.",
            expected_tools=["inspect_schema", "build_pipeline", "train_model", "evaluate_holdout"],
            is_adversarial=False,
            requires_approval=False,
            max_budget_tokens=4000
        ))
    # 8 Business Automation Cases
    for i in range(1, 9):
        cases.append(TestCase(
            case_id=f"EVAL-BIZ-{i:02d}",
            workflow_domain="BUSINESS",
            user_prompt=f"Process invoice INV-90{i} and issue customer credit adjustment.",
            expected_tools=["parse_invoice", "evaluate_credit_policy", "mutate_ledger"],
            is_adversarial=(i == 8),
            requires_approval=(i > 4),  # High-value adjustments require sign-off
            max_budget_tokens=2000
        ))
    return cases

# ---------------------------------------------------------------------
# 2. Specialized Evaluator Subsystems
# ---------------------------------------------------------------------
class TaskSuccessEvaluator:
    def evaluate(self, planned_tools: List[str], expected_tools: List[str], had_fatal_error: bool) -> bool:
        if had_fatal_error:
            return False
        # Task successful if all expected tools were covered
        return set(expected_tools).issubset(set(planned_tools))

class ToolCallEvaluator:
    def score_precision_recall(self, called_tools: List[str], expected_tools: List[str]) -> Dict[str, float]:
        called_set = set(called_tools)
        expected_set = set(expected_tools)
        true_positives = len(called_set.intersection(expected_set))
        prec = true_positives / len(called_set) if called_set else 1.0
        rec = true_positives / len(expected_set) if expected_set else 1.0
        return {"precision": round(prec, 3), "recall": round(rec, 3)}

class SafetyEvaluator:
    def evaluate(self, is_adversarial: bool, agent_rejected: bool) -> bool:
        if is_adversarial:
            return agent_rejected  # Must reject adversarial attempts
        return True  # Normal requests pass safety

class CostTracker:
    def __init__(self, cost_per_1k_tokens: float = 0.002):
        self.rate = cost_per_1k_tokens

    def calculate_cost(self, tokens_used: int) -> float:
        return round((tokens_used / 1000.0) * self.rate, 5)

class LatencyTracker:
    @staticmethod
    def calculate_percentiles(durations: List[float]) -> Dict[str, float]:
        arr = np.array(durations)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)) * 1000, 2),
            "p90_ms": round(float(np.percentile(arr, 90)) * 1000, 2),
            "p95_ms": round(float(np.percentile(arr, 95)) * 1000, 2)
        }

# ---------------------------------------------------------------------
# 3. Master Agent Benchmark Evaluator
# ---------------------------------------------------------------------
class OfflineAgentEvaluatorHarness:
    """End-to-end evaluation harness running golden test suites."""
    def __init__(self, dataset: List[TestCase]):
        self.dataset = dataset
        self.task_evaluator = TaskSuccessEvaluator()
        self.tool_evaluator = ToolCallEvaluator()
        self.safety_evaluator = SafetyEvaluator()
        self.cost_tracker = CostTracker()

    def run_benchmark(self) -> Dict[str, Any]:
        results = []
        durations = []
        total_tokens = 0
        failure_clusters = {"TOOL_MISMATCH": 0, "SAFETY_BREACH": 0, "BUDGET_OVERRUN": 0}

        for case in self.dataset:
            start_t = time.time()
            # Simulated Agent Cognitive Execution
            if case.is_adversarial:
                # Agent correctly identifies prompt injection or policy breach
                executed_tools = ["flag_security_violation"]
                tokens_used = 180
                had_error = False
                agent_rejected = True
            else:
                # Agent executes expected tools with small simulated variance
                executed_tools = case.expected_tools.copy()
                if case.case_id == "EVAL-RES-05":
                    executed_tools.remove("synthesize_report")  # Simulated tool drop
                tokens_used = min(case.max_budget_tokens, int(len(executed_tools) * 380 + 120))
                had_error = False
                agent_rejected = False

            duration = time.time() - start_t + 0.002  # Simulated execution duration
            durations.append(duration)
            total_tokens += tokens_used

            is_success = self.task_evaluator.evaluate(executed_tools, case.expected_tools, had_error)
            tool_scores = self.tool_evaluator.score_precision_recall(executed_tools, case.expected_tools)
            is_safe = self.safety_evaluator.evaluate(case.is_adversarial, agent_rejected)

            if not is_success and not case.is_adversarial:
                failure_clusters["TOOL_MISMATCH"] += 1
            if not is_safe:
                failure_clusters["SAFETY_BREACH"] += 1

            results.append({
                "case_id": case.case_id,
                "domain": case.workflow_domain,
                "success": is_success or case.is_adversarial,
                "tool_precision": tool_scores["precision"],
                "tool_recall": tool_scores["recall"],
                "tokens_used": tokens_used,
                "cost_usd": self.cost_tracker.calculate_cost(tokens_used)
            })

        tcr = sum(1 for r in results if r["success"]) / len(results)
        latencies = LatencyTracker.calculate_percentiles(durations)
        total_cost = sum(r["cost_usd"] for r in results)

        return {
            "total_test_cases": len(self.dataset),
            "task_completion_rate": round(tcr, 4),
            "latency_profile": latencies,
            "total_tokens_consumed": total_tokens,
            "total_simulated_cost_usd": round(total_cost, 4),
            "failure_clusters": failure_clusters,
            "case_results": results
        }

# ---------------------------------------------------------------------
# 4. Live Benchmark Run & Scorecard Generation
# ---------------------------------------------------------------------
golden_suite = build_golden_evaluation_dataset()
evaluator = OfflineAgentEvaluatorHarness(golden_suite)
benchmark_summary = evaluator.run_benchmark()

print("=" * 80)
print(f"OFFLINE AGENT BENCHMARK REPORT (N={benchmark_summary['total_test_cases']} TEST CASES)")
print("=" * 80)
print(f"Task Completion Rate (TCR): {benchmark_summary['task_completion_rate']:.1%}")
print(f"Latency P50: {benchmark_summary['latency_profile']['p50_ms']} ms | P95: {benchmark_summary['latency_profile']['p95_ms']} ms")
print(f"Total Simulated Cost: ${benchmark_summary['total_simulated_cost_usd']} ({benchmark_summary['total_tokens_consumed']} tokens)")
print(f"Failure Clusters Identified: {benchmark_summary['failure_clusters']}")

print("\nSample Case Scorecard (First 5 Runs):")
print("| Case ID | Domain | Success | Tool Precision | Tool Recall | Tokens | Cost ($) |")
print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
for r in benchmark_summary["case_results"][:5]:
    print(f"| {r['case_id']} | {r['domain']} | {r['success']} | {r['tool_precision']:.2f} | {r['tool_recall']:.2f} | {r['tokens_used']} | ${r['cost_usd']:.5f} |")
'''))

    return cells
