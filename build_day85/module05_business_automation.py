"""
build_day85/module05_business_automation.py
Part 2: Building Real-World AI Agent Applications
Chapter 7: Building a Business Automation Agent
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 7 Overview
    cells.append(('markdown', r"""---
## Chapter 7: Building a Business Automation Agent

### 7.1 Enterprise Autonomous Operations & Transactional Integrity
Traditional enterprise workflow automation (such as RPA or hardcoded scripts) breaks when encountered with unstructured emails, inconsistent invoice layouts, or nuanced customer sentiments. Conversely, naive generative AI agents present dangerous operational risks: hallucinating balances, issuing unauthorized refunds, or double-processing transactions during network retries.

A production-grade **Autonomous Business Operations Agent** must operate within six non-negotiable operational principles:
1. **Mathematical Idempotency**: Every mutating operation (e.g., credit issuance, invoice generation) requires an idempotency key (e.g., deterministic hash of customer ID, invoice number, and timestamp). Retrying an identical request produces the exact same outcome without duplicate execution.
2. **Transaction Safety**: Multi-step business workflows execute with two-phase commit or saga-style compensation: if step 3 fails, steps 1 and 2 are rolled back or flagged for human reconciliation.
3. **Role-Based Permission Management**: Agents operate with least-privilege service roles. Read-only agents cannot trigger ledger writes.
4. **Enforced Human Approval Gates**: Any financial transaction or contract amendment exceeding predefined risk thresholds (e.g., > $50) enters an `AWAITING_APPROVAL` state, halting execution until an authorized human manager signs off.
5. **Tamper-Evident Audit Trails**: Every cognitive inference, tool invocation, input parameter, and manager approval is committed to an append-only, timestamped audit log.
6. **Graceful Failure Recovery**: System errors or validation failures trigger safe degradation rather than partial unmonitored execution.

```mermaid
flowchart TD
    IN["Inbound Business Event<br/>(Ticket / Invoice / Pipeline)"] --> WCA["1. Workflow Coordinator Agent<br/>(Idempotency & Router)"]
    WCA --> TCA["2. Ticket Classification Agent<br/>(Category & P1-P3 Priority)"]
    WCA --> IPA["3. Invoice Processing Agent<br/>(Text Extraction & Total Check)"]
    WCA --> SAA["4. Sales Analysis Agent<br/>(Pipeline Velocity & Alerts)"]
    TCA --> CSA["5. Customer Service Agent<br/>(Grounded Resolution)"]
    IPA --> APPR["6. Approval Agent<br/>(Risk & Financial Gate)"]
    CSA --> APPR
    APPR -->|Sensitive / Value > $50| HITL["Manager Approval Gate (Pending Sign-off)"]
    APPR -->|Safe / Approved| LEDGER["Simulated ERP / CRM Ledger Mutation"]
    HITL -->|Signed Off| LEDGER
    LEDGER --> AUDIT["Append-Only Enterprise Audit Trail"]
```

---

### 7.2 The 6 Specialized Business Operations Agents
1. **Workflow Coordinator Agent**: Serves as the central stateful orchestrator, validating idempotency keys, maintaining execution context, and logging audit events.
2. **Ticket Classification Agent**: Ingests unstructured customer inquiries, tags categories (`BILLING`, `DISPUTE`, `TECHNICAL`, `ACCOUNT`), and assigns severity (`P1_CRITICAL` to `P3_NORMAL`).
3. **Customer Service Agent**: Formulates contextual, policy-compliant resolutions based on customer account tier and CRM context.
4. **Invoice Processing Agent**: Parses unstructured invoice receipts, validates arithmetic consistency (`sum(items) + tax == total`), and flags delinquent accounts.
5. **Sales Analysis Agent**: Aggregates CRM pipeline records, computes win rates, highlights stalled enterprise deals, and generates recommended follow-ups.
6. **Approval Agent**: Enforces corporate financial governance, halting high-value credits or contracts for executive review.
"""))

    # Executable Code Cell: Complete Business Automation System
    cells.append(('code', r'''# =====================================================================
# Chapter 7: Complete Business Process Automation Agent Implementation
# Demonstrating: 6 Specialized Agents, Idempotent Execution,
# Arithmetic Invoice Auditing, Approval Gates, and Tamper-Proof Audit Trail.
# =====================================================================

import hashlib
import json
import re
from datetime import datetime, date, timezone
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict

# ---------------------------------------------------------------------
# 1. Simulated Enterprise Relational State (In-Memory Mock ERP / CRM)
# ---------------------------------------------------------------------
CUSTOMER_DB = {
    "CUST-101": {"name": "Apex Cloud Systems", "tier": "Enterprise VIP", "arr": 120000.0, "status": "ACTIVE"},
    "CUST-102": {"name": "BioHealth Analytics", "tier": "Mid-Market", "arr": 45000.0, "status": "ACTIVE"},
    "CUST-103": {"name": "Nova Dynamics", "tier": "Startup", "arr": 12000.0, "status": "DELINQUENT"}
}

SALES_PIPELINE = [
    {"deal_id": "DEAL-501", "customer_id": "CUST-101", "title": "Enterprise Add-on: AI Nodes", "value": 35000.0, "stage": "Negotiation", "last_contact_days": 18},
    {"deal_id": "DEAL-502", "customer_id": "CUST-102", "title": "Seat Expansion (50 users)", "value": 15000.0, "stage": "Proposal Sent", "last_contact_days": 3},
    {"deal_id": "DEAL-503", "customer_id": "CUST-103", "title": "Platform Renewal Year 2", "value": 12000.0, "stage": "Stalled", "last_contact_days": 34}
]

INVOICE_DB = {
    "INV-901": {"customer_id": "CUST-101", "subtotal": 10000.0, "tax": 800.0, "total": 10800.0, "due_date": "2026-12-01", "status": "PENDING"},
    "INV-902": {"customer_id": "CUST-103", "subtotal": 3000.0, "tax": 240.0, "total": 3240.0, "due_date": "2026-10-15", "status": "OVERDUE"}
}

# ---------------------------------------------------------------------
# 2. Specialized Business Sub-Agents
# ---------------------------------------------------------------------
class TicketClassificationAgent:
    """Categorizes support inquiries and assigns priority based on urgency keywords."""
    def classify_ticket(self, ticket_id: str, subject: str, body: str) -> Dict[str, Any]:
        text = f"{subject} {body}".lower()
        
        # Category classification
        if any(w in text for w in ["charge", "refund", "invoice", "payment", "billing", "credit"]):
            category = "BILLING"
        elif any(w in text for w in ["crash", "error", "500", "down", "outage", "bug"]):
            category = "TECHNICAL"
        elif any(w in text for w in ["cancel", "dispute", "lawyer", "angry", "churn"]):
            category = "DISPUTE"
        else:
            category = "GENERAL_INQUIRY"
            
        # Priority classification
        if any(w in text for w in ["outage", "production down", "critical", "immediate", "dispute"]):
            priority = "P1_CRITICAL"
        elif any(w in text for w in ["urgent", "blocked", "fail"]):
            priority = "P2_HIGH"
        else:
            priority = "P3_NORMAL"
            
        return {
            "ticket_id": ticket_id,
            "category": category,
            "priority": priority,
            "sentiment": "HOSTILE" if "dispute" in text or "angry" in text else "NEUTRAL"
        }

class CustomerServiceAgent:
    """Drafts tailored resolutions aligned with customer contract tier."""
    def draft_resolution(self, ticket_info: Dict[str, Any], customer: Dict[str, Any]) -> Dict[str, Any]:
        tier = customer.get("tier", "Standard")
        category = ticket_info["category"]
        priority = ticket_info["priority"]
        
        if category == "BILLING" and priority == "P1_CRITICAL":
            recommendation = (
                f"As an {tier} partner, we have paused billing collection on the disputed item. "
                "Our senior billing specialist will audit the line items within 2 business hours."
            )
            suggested_action = "REQUEST_FEE_CREDIT_REVIEW"
            credit_amount = 85.0
        elif category == "TECHNICAL":
            recommendation = f"Dedicated engineering ticket created with SLA target of 4 hours under your {tier} plan."
            suggested_action = "DISPATCH_DEV_TRIAGE"
            credit_amount = 0.0
        else:
            recommendation = "Standard inquiry logged. Account representative notified."
            suggested_action = "STANDARD_REPLY"
            credit_amount = 0.0
            
        return {
            "ticket_id": ticket_info["ticket_id"],
            "recommended_reply": recommendation,
            "suggested_action": suggested_action,
            "proposed_credit_amount": credit_amount
        }

class InvoiceProcessingAgent:
    """Extracts line items from unstructured text and audits mathematical integrity."""
    def process_invoice_text(self, invoice_text: str) -> Dict[str, Any]:
        # Regex extraction
        inv_match = re.search(r'Invoice\s*#?:\s*([A-Z0-9\-]+)', invoice_text, re.IGNORECASE)
        inv_id = inv_match.group(1) if inv_match else "INV-UNKNOWN"
        
        subtotal_match = re.search(r'Subtotal:\s*\$?([\d,]+\.\d{2})', invoice_text)
        subtotal = float(subtotal_match.group(1).replace(',', '')) if subtotal_match else 0.0
        
        tax_match = re.search(r'Tax:\s*\$?([\d,]+\.\d{2})', invoice_text)
        tax = float(tax_match.group(1).replace(',', '')) if tax_match else 0.0
        
        total_match = re.search(r'Total:\s*\$?([\d,]+\.\d{2})', invoice_text)
        total = float(total_match.group(1).replace(',', '')) if total_match else 0.0
        
        # Mathematical verification
        expected_total = round(subtotal + tax, 2)
        discrepancy = round(abs(total - expected_total), 2)
        is_arithmetically_valid = discrepancy < 0.01
        
        return {
            "invoice_id": inv_id,
            "extracted_subtotal": subtotal,
            "extracted_tax": tax,
            "extracted_total": total,
            "expected_total": expected_total,
            "is_valid": is_arithmetically_valid,
            "discrepancy": discrepancy
        }

    def check_delinquent_invoices(self, invoices: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        overdue = []
        for inv_id, data in invoices.items():
            if data.get("status") == "OVERDUE":
                overdue.append({
                    "invoice_id": inv_id,
                    "customer_id": data["customer_id"],
                    "amount_due": data["total"],
                    "due_date": data["due_date"]
                })
        return overdue

class SalesAnalysisAgent:
    """Evaluates CRM pipeline health and flags stagnant opportunities."""
    def analyze_pipeline(self, deals: List[Dict[str, Any]], stagnation_threshold_days: int = 14) -> Dict[str, Any]:
        total_pipeline_val = sum(d["value"] for d in deals)
        stagnant_deals = [d for d in deals if d["last_contact_days"] >= stagnation_threshold_days]
        
        recommendations = []
        for sd in stagnant_deals:
            recommendations.append(
                f"Action Required for {sd['deal_id']} ({sd['title']}): Inactive for {sd['last_contact_days']} days. "
                "Trigger automated executive re-engagement email."
            )
            
        return {
            "active_deal_count": len(deals),
            "total_pipeline_value": total_pipeline_val,
            "stagnant_deal_count": len(stagnant_deals),
            "stagnant_deals": stagnant_deals,
            "recommended_sales_actions": recommendations
        }

class ApprovalAgent:
    """Enforces enterprise financial and policy controls on proposed actions."""
    def __init__(self, human_approval_threshold_dollars: float = 50.0):
        self.threshold = human_approval_threshold_dollars

    def evaluate_mutation(self, action_type: str, amount: float, customer_tier: str) -> Dict[str, Any]:
        if amount > self.threshold:
            return {
                "decision": "REQUIRES_HUMAN_APPROVAL",
                "approval_required": True,
                "reason": f"Financial adjustment of ${amount:.2f} exceeds standard automated limit (${self.threshold:.2f}).",
                "required_signoff_role": "Finance Operations Lead"
            }
        else:
            return {
                "decision": "AUTO_APPROVED",
                "approval_required": False,
                "reason": f"Amount of ${amount:.2f} is within safe operational autonomy bounds."
            }

# ---------------------------------------------------------------------
# 3. Master Workflow Coordinator with Idempotency & Audit Trail
# ---------------------------------------------------------------------
class EnterpriseOperationsCoordinator:
    """Stateful orchestrator executing business automation flows with audit logging."""
    def __init__(self):
        self.classifier = TicketClassificationAgent()
        self.support = CustomerServiceAgent()
        self.invoicing = InvoiceProcessingAgent()
        self.sales = SalesAnalysisAgent()
        self.approval = ApprovalAgent(human_approval_threshold_dollars=50.0)
        
        self.processed_idempotency_keys: Dict[str, Dict[str, Any]] = {}
        self.audit_trail: List[Dict[str, Any]] = []

    def _generate_idempotency_key(self, payload: str) -> str:
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]

    def _log_audit(self, event_type: str, details: Dict[str, Any]):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "details": details
        }
        self.audit_trail.append(entry)

    def process_support_flow(self, ticket_id: str, customer_id: str, subject: str, body: str, manager_override: bool = False) -> Dict[str, Any]:
        payload_sig = f"{ticket_id}-{customer_id}-{subject}"
        idem_key = self._generate_idempotency_key(payload_sig)
        
        # Idempotency Check: Prevent duplicate execution
        if idem_key in self.processed_idempotency_keys:
            self._log_audit("IDEMPOTENT_REPLAY", {"key": idem_key, "ticket_id": ticket_id})
            return {"status": "CACHED_RESPONSE", "data": self.processed_idempotency_keys[idem_key]}

        # 1. Classification
        ticket_meta = self.classifier.classify_ticket(ticket_id, subject, body)
        customer = CUSTOMER_DB.get(customer_id, {"name": "Unknown", "tier": "Standard"})
        
        # 2. Resolution Drafting
        resolution = self.support.draft_resolution(ticket_meta, customer)
        
        # 3. Approval Gate Evaluation
        credit_amount = resolution["proposed_credit_amount"]
        approval_gate = self.approval.evaluate_mutation(
            action_type=resolution["suggested_action"],
            amount=credit_amount,
            customer_tier=customer["tier"]
        )
        
        # 4. Final Disposition
        if approval_gate["approval_required"] and not manager_override:
            final_status = "PENDING_MANAGER_APPROVAL"
            execution_detail = f"Halted: {approval_gate['reason']}"
        else:
            final_status = "EXECUTED"
            execution_detail = f"Credit of ${credit_amount:.2f} credited to account {customer_id}."

        result_payload = {
            "ticket_id": ticket_id,
            "customer": customer["name"],
            "tier": customer["tier"],
            "classification": ticket_meta,
            "draft_resolution": resolution["recommended_reply"],
            "approval_gate": approval_gate,
            "final_status": final_status,
            "execution_detail": execution_detail
        }
        
        # Cache for idempotency and commit to audit log
        self.processed_idempotency_keys[idem_key] = result_payload
        self._log_audit("SUPPORT_WORKFLOW_PROCESSED", {"idempotency_key": idem_key, "result": result_payload})
        return result_payload

# ---------------------------------------------------------------------
# 4. Live Demonstration Across All 10 Business Tasks
# ---------------------------------------------------------------------
coordinator = EnterpriseOperationsCoordinator()

print("=" * 80)
print("TASK 1 - 3: PROCESS CRITICAL SUPPORT TICKET WITH APPROVAL GATE")
print("=" * 80)
ticket_res = coordinator.process_support_flow(
    ticket_id="TCK-8812",
    customer_id="CUST-101",
    subject="Dispute: Incorrect charge on recent cloud deployment",
    body="We noticed an unexpected $85.00 charge on our statement. This was during your outage. Please credit immediately."
)
print(json.dumps(ticket_res, indent=2))

print("\n" + "=" * 80)
print("TASK 4 - 6: INVOICE EXTRACTION, ARITHMETIC AUDIT & DELINQUENCY CHECK")
print("=" * 80)
raw_invoice_text = """
ACME Cloud Billing Department
Invoice #: INV-44901
Date: 2026-11-10
Customer ID: CUST-102

Line Items:
1. Kubernetes Dedicated Cluster - $8,200.00
2. Cloud Storage Multi-Region - $1,500.00

Subtotal: $9,700.00
Tax: $776.00
Total: $10,476.00
"""
invoice_audit = coordinator.invoicing.process_invoice_text(raw_invoice_text)
print(f"Extracted Invoice: {invoice_audit['invoice_id']}")
print(f"Subtotal: ${invoice_audit['extracted_subtotal']:,.2f} | Tax: ${invoice_audit['extracted_tax']:,.2f} | Total: ${invoice_audit['extracted_total']:,.2f}")
print(f"Arithmetic Validation: {invoice_audit['is_valid']} (Discrepancy: ${invoice_audit['discrepancy']})")

overdue_invoices = coordinator.invoicing.check_delinquent_invoices(INVOICE_DB)
print(f"\nDelinquent Overdue Invoices Found: {len(overdue_invoices)}")
for oi in overdue_invoices:
    print(f" -> {oi['invoice_id']} for customer {oi['customer_id']}: ${oi['amount_due']:,.2f} overdue since {oi['due_date']}")

print("\n" + "=" * 80)
print("TASK 7 - 8: SALES PIPELINE VELOCITY & STAGNATION ANALYSIS")
print("=" * 80)
pipeline_summary = coordinator.sales.analyze_pipeline(SALES_PIPELINE, stagnation_threshold_days=14)
print(f"Active Deals: {pipeline_summary['active_deal_count']} | Total Value: ${pipeline_summary['total_pipeline_value']:,.2f}")
print(f"Stagnant Deals (>= 14 days inactive): {pipeline_summary['stagnant_deal_count']}")
for rec in pipeline_summary["recommended_sales_actions"]:
    print(f"  * {rec}")

print("\n" + "=" * 80)
print("TASK 9 - 10: IDEMPOTENCY TEST & AUDIT TRAIL LOGGING")
print("=" * 80)
# Re-submitting the exact same ticket to prove idempotency
replay_res = coordinator.process_support_flow(
    ticket_id="TCK-8812",
    customer_id="CUST-101",
    subject="Dispute: Incorrect charge on recent cloud deployment",
    body="We noticed an unexpected $85.00 charge on our statement. This was during your outage. Please credit immediately."
)
print(f"Idempotent Replay Status: {replay_res['status']}")

print(f"\nAudit Log Entries Recorded: {len(coordinator.audit_trail)}")
for entry in coordinator.audit_trail:
    print(f"[{entry['timestamp']}] {entry['event_type']}")
'''))

    return cells
