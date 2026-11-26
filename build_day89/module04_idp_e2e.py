"""
build_day89/module04_idp_e2e.py
PART 6 — Intelligent Document Processing (IDP)
PART 7 — End-to-End Business Process Automation (5 Workflows)
"""

def get_cells():
    cells = []

    # PART 6 Markdown
    cells.append(('markdown', r"""---
# PART 6 — Intelligent Document Processing (IDP)

### 6.1 IDP Pipeline Architecture
An **Intelligent Document Processing** pipeline automates the lifecycle of business documents:

| Stage | Technique | Purpose |
| :--- | :--- | :--- |
| **Ingestion** | File reader / email attachment handler | Normalize input to plain text |
| **Classification** | Keyword + confidence scoring (optionally ML) | Route to correct extraction template |
| **Extraction** | Regex / template matching (optionally OCR) | Pull structured fields from text |
| **Validation** | Business rules, duplicate detection | Ensure extracted data is sane |
| **PO Matching** | Fuzzy tolerance check against purchase orders | 3-way match (PO + receipt + invoice) |
| **Human Review** | Confidence gating (`conf < threshold`) | Low-confidence extractions are queued for human verification |
| **Posting** | ERP API call | Create / update financial records |

> **Note**: Real-world OCR (Tesseract, Azure Form Recognizer) is an *optional* integration.
> This notebook uses regex-based extraction on simulated text — no external service needed.
"""))

    # PART 6 Code Cell
    cells.append(('code', r'''"""
Part 6 Implementation: Intelligent Document Processing Pipeline
Covers DocumentClassifier, FieldExtractor, DuplicateDetector, POMatcher,
ConfidenceGate, and full IDP pipeline orchestration.
"""
import re
import hashlib
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

@dataclass
class Document:
    doc_id: str
    raw_text: str
    doc_type: Optional[str] = None
    fields: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    status: str = "ingested"

class DocumentClassifier:
    """Keyword-based document classification with confidence."""
    RULES = {
        "invoice": {"keywords": ["invoice", "total", "amount due", "bill to"], "weight": 0.25},
        "purchase_order": {"keywords": ["purchase order", "po number", "ship to", "qty"], "weight": 0.25},
        "receipt": {"keywords": ["receipt", "paid", "transaction", "thank you"], "weight": 0.25},
    }

    def classify(self, text: str) -> Tuple[str, float]:
        text_lower = text.lower()
        scores = {}
        for doc_type, rule in self.RULES.items():
            hits = sum(1 for kw in rule["keywords"] if kw in text_lower)
            scores[doc_type] = hits * rule["weight"]
        best = max(scores, key=scores.get)
        return best, round(min(scores[best], 1.0), 3)

class FieldExtractor:
    """Regex-based field extraction from document text."""
    PATTERNS = {
        "date": r"(?:Date|Invoice Date|PO Date)[:\s]+(\d{4}[-/]\d{2}[-/]\d{2})",
        "number": r"(?:Invoice|PO|Receipt)\s*#?[:\s]*([\w\-]+)",
        "amount": r"(?:Total|Amount Due|Grand Total)[:\s]*\$?([\d,]+\.?\d*)",
        "customer": r"(?:Bill To|Customer|Buyer)[:\s]*([\w\s]+?)(?:\n|$)",
        "vendor": r"(?:From|Vendor|Supplier|Seller)[:\s]*([\w\s]+?)(?:\n|$)",
    }

    def extract(self, text: str) -> Tuple[Dict[str, Any], float]:
        fields = {}
        matched = 0
        for name, pattern in self.PATTERNS.items():
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                val = m.group(1).strip()
                if name == "amount":
                    val = float(val.replace(",", ""))
                fields[name] = val
                matched += 1
        confidence = round(matched / len(self.PATTERNS), 3)
        return fields, confidence

class DuplicateDetector:
    """Hash-based duplicate document detection."""
    def __init__(self):
        self.seen_hashes: set = set()

    def is_duplicate(self, text: str) -> bool:
        h = hashlib.sha256(text.strip().lower().encode()).hexdigest()
        if h in self.seen_hashes:
            return True
        self.seen_hashes.add(h)
        return False

class POMatcher:
    """Matches invoice amounts against purchase orders within tolerance."""
    def __init__(self, tolerance_pct: float = 2.0):
        self.tolerance_pct = tolerance_pct
        self.purchase_orders: Dict[str, float] = {}

    def register_po(self, po_number: str, amount: float):
        self.purchase_orders[po_number] = amount

    def match(self, po_number: str, invoice_amount: float) -> Dict[str, Any]:
        if po_number not in self.purchase_orders:
            return {"matched": False, "reason": "PO not found"}
        po_amount = self.purchase_orders[po_number]
        diff_pct = abs(invoice_amount - po_amount) / po_amount * 100
        matched = diff_pct <= self.tolerance_pct
        return {"matched": matched, "po_amount": po_amount, "invoice_amount": invoice_amount, "diff_pct": round(diff_pct, 2)}

class IDPPipeline:
    """Full IDP pipeline: classify -> extract -> dedup -> PO match -> confidence gate."""
    def __init__(self, confidence_threshold: float = 0.6):
        self.classifier = DocumentClassifier()
        self.extractor = FieldExtractor()
        self.dedup = DuplicateDetector()
        self.po_matcher = POMatcher()
        self.threshold = confidence_threshold
        self.processed: List[Document] = []

    def process(self, doc: Document) -> Document:
        # 1. Duplicate check
        if self.dedup.is_duplicate(doc.raw_text):
            doc.status = "DUPLICATE_BLOCKED"
            self.processed.append(doc)
            return doc

        # 2. Classify
        doc.doc_type, cls_conf = self.classifier.classify(doc.raw_text)

        # 3. Extract
        doc.fields, ext_conf = self.extractor.extract(doc.raw_text)
        doc.confidence = round((cls_conf + ext_conf) / 2, 3)

        # 4. PO matching (if invoice)
        if doc.doc_type == "invoice" and "number" in doc.fields and "amount" in doc.fields:
            match_result = self.po_matcher.match(doc.fields["number"], doc.fields["amount"])
            doc.fields["po_match"] = match_result

        # 5. Confidence gate
        if doc.confidence >= self.threshold:
            doc.status = "AUTO_APPROVED"
        else:
            doc.status = "NEEDS_HUMAN_REVIEW"

        self.processed.append(doc)
        return doc

# --- Demo ---
pipeline = IDPPipeline(confidence_threshold=0.5)
pipeline.po_matcher.register_po("INV-2024-0055", 2500.00)
pipeline.po_matcher.register_po("INV-2024-0056", 7200.00)

docs = [
    Document("DOC-001", """Invoice
Date: 2024-09-15
Invoice #: INV-2024-0055
Total: $2,500.00
Bill To: Acme Corp
From: GlobalTech Supplies
"""),
    Document("DOC-002", """Invoice
Date: 2024-09-16
Invoice #: INV-2024-0056
Amount Due: $7,350.00
Customer: Beta LLC
Vendor: MegaSupply Inc
"""),
    Document("DOC-003", """Receipt
Date: 2024-09-17
Receipt #: REC-9910
Total: $150.00
Paid by: John Smith
"""),
]

for doc in docs:
    result = pipeline.process(doc)
    print(f"{result.doc_id} | type={result.doc_type} | conf={result.confidence} | status={result.status} | fields={result.fields}")

# Test duplicate detection
dup_doc = Document("DOC-004", docs[0].raw_text)
dup_result = pipeline.process(dup_doc)
print(f"\nDuplicate test: {dup_result.doc_id} -> status={dup_result.status}")
print(f"\nTotal processed: {len(pipeline.processed)}")
'''))

    # PART 7 Markdown
    cells.append(('markdown', r"""---
# PART 7 — End-to-End Business Process Automation (5 Complete Workflows)

We now combine the `WorkflowEngine`, `CRMConnector`, `ERPConnector`, and `IDPPipeline` to demonstrate five realistic business processes:

1. **Purchase-to-Pay (P2P)**: Requisition → Approval → PO → Goods Receipt → Invoice Match → Payment
2. **Order-to-Cash (O2C)**: Order → Stock Check → Pick/Pack → Invoice → Payment Reconciliation
3. **Employee Onboarding**: Offer → Doc Verification → HRIS + IT + Security Provisioning
4. **Customer Support Ticket**: Classify → Priority → KB Search → Draft Reply → Escalation Gate
5. **Invoice Automation**: IDP Ingest → Extract → Validate → PO Match → Auto-Approve / Human Review

Each workflow is built as a `WorkflowDefinition` with explicit tasks, DAG dependencies, approval gates, and error handling.
"""))

    # PART 7 Code Cell
    cells.append(('code', r'''"""
Part 7 Implementation: 5 End-to-End Business Process Workflows
Each workflow demonstrates realistic task chaining, conditional branching,
human approval gates, and error recovery patterns.
"""
import numpy as np
rng_e2e = np.random.default_rng(42)

# ---- Workflow 1: Purchase-to-Pay (P2P) ----
print("=" * 70)
print("WORKFLOW 1: Purchase-to-Pay (P2P)")
print("=" * 70)

p2p_engine = WorkflowEngine(CheckpointManager(), RetryManager(), ApprovalManager(), WorkflowLogger())

def p2p_validate(ctx):
    print("  [P2P] Validating requisition...")
    return {"validated": True, "department": "Engineering"}

def p2p_budget_check(ctx):
    print(f"  [P2P] Budget check: amount=${ctx['amount']}")
    return {"budget_available": ctx["amount"] <= 50000}

def p2p_approve(ctx):
    print("  [P2P] Manager approval granted (simulated)")
    return {"approved_by": "dept_manager@company.test"}

def p2p_issue_po(ctx):
    po_id = f"PO-{rng_e2e.integers(10000, 99999)}"
    print(f"  [P2P] Purchase Order issued: {po_id}")
    return {"po_id": po_id}

def p2p_goods_receipt(ctx):
    print(f"  [P2P] Goods received for {ctx['po_id']}")
    return {"goods_received": True}

def p2p_payment(ctx):
    print(f"  [P2P] Payment of ${ctx['amount']} scheduled")
    return {"payment_scheduled": True}

p2p_wf = WorkflowDefinition("p2p", "Purchase-to-Pay")
p2p_wf.add_task(WorkflowTask("validate", "Validate Requisition", p2p_validate))
p2p_wf.add_task(WorkflowTask("budget", "Budget Check", p2p_budget_check, dependencies=["validate"]))
p2p_wf.add_task(WorkflowTask("approve", "Manager Approval", p2p_approve, dependencies=["budget"], requires_approval=True))
p2p_wf.add_task(WorkflowTask("issue_po", "Issue PO", p2p_issue_po, dependencies=["approve"]))
p2p_wf.add_task(WorkflowTask("receive", "Goods Receipt", p2p_goods_receipt, dependencies=["issue_po"]))
p2p_wf.add_task(WorkflowTask("pay", "Schedule Payment", p2p_payment, dependencies=["receive"]))
p2p_engine.register(p2p_wf)

inst_p2p = p2p_engine.start("p2p", {"amount": 8500, "item": "AI Server Cluster"})
print(f"  P2P paused for approval: state={inst_p2p.state}")
inst_p2p = p2p_engine.submit_approval_and_resume(inst_p2p.instance_id, "manager@company.test", True)
print(f"  P2P final state: {inst_p2p.state} | Completed: {inst_p2p.completed_tasks}")

# ---- Workflow 2: Order-to-Cash (O2C) ----
print("\n" + "=" * 70)
print("WORKFLOW 2: Order-to-Cash (O2C)")
print("=" * 70)

o2c_engine = WorkflowEngine(CheckpointManager(), RetryManager(), ApprovalManager(), WorkflowLogger())

def o2c_stock_check(ctx):
    print(f"  [O2C] Stock check for {ctx['sku']}: available=15")
    return {"stock_ok": True, "qty_available": 15}

def o2c_pick_pack(ctx):
    print(f"  [O2C] Picking {ctx['qty']} units of {ctx['sku']}")
    return {"picked": True}

def o2c_invoice(ctx):
    total = ctx["qty"] * ctx.get("unit_price", 1350.0)
    print(f"  [O2C] Invoice generated: ${total:.2f}")
    return {"invoice_total": total}

def o2c_payment(ctx):
    print(f"  [O2C] Payment of ${ctx['invoice_total']:.2f} received")
    return {"paid": True}

o2c_wf = WorkflowDefinition("o2c", "Order-to-Cash")
o2c_wf.add_task(WorkflowTask("stock", "Stock Check", o2c_stock_check))
o2c_wf.add_task(WorkflowTask("pick", "Pick and Pack", o2c_pick_pack, dependencies=["stock"]))
o2c_wf.add_task(WorkflowTask("invoice", "Generate Invoice", o2c_invoice, dependencies=["pick"]))
o2c_wf.add_task(WorkflowTask("payment", "Receive Payment", o2c_payment, dependencies=["invoice"]))
o2c_engine.register(o2c_wf)

inst_o2c = o2c_engine.start("o2c", {"customer": "Apex Corp", "sku": "SKU-LAPTOP", "qty": 3, "unit_price": 1350.0})
print(f"  O2C final state: {inst_o2c.state}")

# ---- Workflow 3: Employee Onboarding ----
print("\n" + "=" * 70)
print("WORKFLOW 3: Employee Onboarding")
print("=" * 70)

onb_engine = WorkflowEngine(CheckpointManager(), RetryManager(), ApprovalManager(), WorkflowLogger())

def onb_verify_docs(ctx):
    print(f"  [ONBOARD] Verifying documents for {ctx['employee_name']}")
    return {"docs_verified": True}

def onb_hr_approval(ctx):
    print("  [ONBOARD] HR approval granted")
    return {"hr_approved": True}

def onb_create_hris(ctx):
    print("  [ONBOARD] HRIS record created")
    return {"hris_id": "HRIS-20261"}

def onb_it_setup(ctx):
    print("  [ONBOARD] Laptop + email provisioned")
    return {"it_setup": True}

def onb_rbac(ctx):
    print(f"  [ONBOARD] RBAC role '{ctx['role']}' assigned")
    return {"rbac_assigned": True}

onb_wf = WorkflowDefinition("onboard", "Employee Onboarding")
onb_wf.add_task(WorkflowTask("docs", "Verify Documents", onb_verify_docs))
onb_wf.add_task(WorkflowTask("hr", "HR Approval", onb_hr_approval, dependencies=["docs"], requires_approval=True))
onb_wf.add_task(WorkflowTask("hris", "Create HRIS Record", onb_create_hris, dependencies=["hr"]))
onb_wf.add_task(WorkflowTask("it", "IT Setup", onb_it_setup, dependencies=["hr"]))
onb_wf.add_task(WorkflowTask("rbac", "Assign RBAC", onb_rbac, dependencies=["hr"]))
onb_engine.register(onb_wf)

inst_onb = onb_engine.start("onboard", {"employee_name": "Sara Khan", "role": "Data Engineer"})
inst_onb = onb_engine.submit_approval_and_resume(inst_onb.instance_id, "hr_director@co.test", True)
print(f"  Onboarding final state: {inst_onb.state} | Completed: {inst_onb.completed_tasks}")

# ---- Workflow 4: Customer Support Ticket ----
print("\n" + "=" * 70)
print("WORKFLOW 4: Customer Support Ticket Resolution")
print("=" * 70)

sup_engine = WorkflowEngine(CheckpointManager(), RetryManager(), ApprovalManager(), WorkflowLogger())

MOCK_KB = {
    "billing": "To update billing, go to Settings > Billing > Update Payment Method.",
    "password": "Reset your password at Settings > Security > Reset Password.",
    "api": "Refer to docs.example.com/api for the latest API reference.",
}

def sup_classify(ctx):
    text = ctx.get("ticket_text", "").lower()
    if "bill" in text or "charge" in text:
        category, priority = "billing", "medium"
    elif "password" in text or "login" in text:
        category, priority = "password", "low"
    elif "api" in text or "error" in text:
        category, priority = "api", "high"
    else:
        category, priority = "general", "medium"
    print(f"  [SUPPORT] Classified: {category} | Priority: {priority}")
    return {"category": category, "priority": priority}

def sup_kb_search(ctx):
    answer = MOCK_KB.get(ctx["category"], "No KB article found. Escalating to agent.")
    print(f"  [SUPPORT] KB answer: {answer[:60]}...")
    return {"kb_answer": answer}

def sup_draft_reply(ctx):
    reply = f"Dear Customer,\n\n{ctx['kb_answer']}\n\nBest regards,\nSupport Team"
    print("  [SUPPORT] Draft reply prepared")
    return {"draft_reply": reply}

def sup_send(ctx):
    print("  [SUPPORT] Reply sent to customer")
    return {"sent": True}

sup_wf = WorkflowDefinition("support", "Support Ticket")
sup_wf.add_task(WorkflowTask("classify", "Classify Ticket", sup_classify))
sup_wf.add_task(WorkflowTask("kb", "KB Search", sup_kb_search, dependencies=["classify"]))
sup_wf.add_task(WorkflowTask("draft", "Draft Reply", sup_draft_reply, dependencies=["kb"]))
sup_wf.add_task(WorkflowTask("escalate", "Escalation Gate", None, dependencies=["draft"],
                              requires_approval=True, condition=lambda c: c.get("priority") == "high"))
sup_wf.add_task(WorkflowTask("send", "Send Reply", sup_send, dependencies=["draft"]))
sup_engine.register(sup_wf)

inst_sup = sup_engine.start("support", {"ticket_text": "I can't login to my account, password not working"})
print(f"  Support final state: {inst_sup.state} | Completed: {inst_sup.completed_tasks}")

# ---- Workflow 5: Invoice Automation (using IDP) ----
print("\n" + "=" * 70)
print("WORKFLOW 5: Invoice Automation with IDP")
print("=" * 70)

inv_engine = WorkflowEngine(CheckpointManager(), RetryManager(), ApprovalManager(), WorkflowLogger())

def inv_ingest(ctx):
    doc = Document("AUTO-001", ctx["invoice_text"])
    result = pipeline.process(doc)
    print(f"  [INVOICE] IDP: type={result.doc_type} conf={result.confidence} status={result.status}")
    return {"idp_result": result.fields, "idp_status": result.status, "idp_conf": result.confidence}

def inv_validate(ctx):
    valid = "amount" in ctx.get("idp_result", {})
    print(f"  [INVOICE] Validation: {'PASS' if valid else 'FAIL'}")
    return {"validation_passed": valid}

def inv_post(ctx):
    print(f"  [INVOICE] Posted to ERP: amount=${ctx['idp_result'].get('amount', 0)}")
    return {"posted": True}

inv_wf = WorkflowDefinition("invoice_auto", "Invoice Automation")
inv_wf.add_task(WorkflowTask("ingest", "IDP Ingest", inv_ingest))
inv_wf.add_task(WorkflowTask("validate", "Validate Extraction", inv_validate, dependencies=["ingest"]))
inv_wf.add_task(WorkflowTask("review", "Human Review", None, dependencies=["validate"],
                              requires_approval=True, condition=lambda c: c.get("idp_status") == "NEEDS_HUMAN_REVIEW"))
inv_wf.add_task(WorkflowTask("post", "Post to ERP", inv_post, dependencies=["validate"]))
inv_engine.register(inv_wf)

new_invoice_text = """Invoice
Date: 2024-10-01
Invoice #: INV-2024-0099
Total: $3,450.00
Bill To: Delta Industries
From: TechParts Ltd
"""

inst_inv = inv_engine.start("invoice_auto", {"invoice_text": new_invoice_text})
print(f"  Invoice Automation final state: {inst_inv.state} | Completed: {inst_inv.completed_tasks}")

print("\n✅ All 5 end-to-end workflows demonstrated successfully.")
'''))

    return cells
