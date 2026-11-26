"""
build_day89/module03_crm_erp.py
PART 4 — AI-Powered CRM Automation
PART 5 — ERP Systems and Enterprise Integration
"""

def get_cells():
    cells = []

    # PART 4 Markdown
    cells.append(('markdown', r"""---
# PART 4 — AI-Powered CRM Automation

### 4.1 CRM Architecture & AI Capabilities
A modern **Customer Relationship Management (CRM)** platform unifies:
- **Core Entities**: `Accounts` (companies), `Contacts` (people), `Leads` (unqualified prospects), `Opportunities` (active revenue deals in `Sales Pipelines`), `Interactions` (calls/emails), and `Support History`.
- **AI Automation Layer**:
  1. **Rule-Based + ML Lead Scoring**: Combines transparent business thresholds with `scikit-learn` conversion probabilities (`train_test_split` + `Pipeline`).
  2. **Customer Segmentation & CLV**: Groups accounts by revenue/engagement (`Enterprise Champions`, `Growth`, `At-Risk`).
  3. **Churn-Risk Identification & Follow-Up Scheduling**: Flags low-activity accounts with high open support tickets and triggers automated next-best-action emails.
  4. **Real-World Integration**: Production CRMs (Salesforce, HubSpot) synchronize via REST APIs and webhooks (`contact.created`, `deal.stage_changed`). Here we use an offline `CRMConnector` mock.
"""))

    # PART 4 Code Cell: Synthetic CRM + ML Lead Scoring + CRMConnector
    cells.append(('code', r'''"""
Part 4 Implementation: AI-Powered CRM Automation & Reusable CRMConnector
Covers customer data management, qualification, rule-based + ML lead scoring (sklearn Pipeline),
segmentation, follow-up scheduling, interaction summaries, pipeline analytics, churn risk,
and deterministic offline sales email drafting.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

class CRMConnector:
    """Offline mock CRM connector simulating accounts, leads, opportunities, and interactions."""
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.leads_df = self._generate_synthetic_leads(180)
        self.customers_df = self._generate_synthetic_customers(90)
        self.lead_model: Optional[Pipeline] = None

    def _generate_synthetic_leads(self, n: int) -> pd.DataFrame:
        emp = self.rng.integers(10, 1500, size=n)
        visits = self.rng.integers(1, 35, size=n)
        demo_req = self.rng.choice([0, 1], size=n, p=[0.65, 0.35])
        email_opens = self.rng.integers(0, 15, size=n)
        budget_k = np.round(self.rng.uniform(5, 120, size=n), 1)
        # Underlying conversion propensity with noise
        logit = -2.8 + 0.0012 * emp + 0.08 * visits + 1.4 * demo_req + 0.10 * email_opens + 0.015 * budget_k + self.rng.normal(0, 0.6, size=n)
        prob = 1.0 / (1.0 + np.exp(-logit))
        converted = (prob > 0.52).astype(int)
        return pd.DataFrame({
            "lead_id": [f"LD-{1000+i}" for i in range(n)],
            "company": [f"LeadCorp_{i}" for i in range(n)],
            "employees": emp,
            "site_visits": visits,
            "demo_requested": demo_req,
            "email_opens": email_opens,
            "est_budget_k": budget_k,
            "pipeline_stage": self.rng.choice(["New", "Qualified", "Proposal", "Negotiation"], size=n, p=[0.35, 0.30, 0.20, 0.15]),
            "converted": converted,
        })

    def _generate_synthetic_customers(self, n: int) -> pd.DataFrame:
        mrr = np.round(self.rng.choice([99, 299, 999, 2400], size=n, p=[0.4, 0.3, 0.2, 0.1]), 2)
        tenure_mo = self.rng.integers(1, 36, size=n)
        tickets_30d = self.rng.integers(0, 9, size=n)
        days_since_login = self.rng.integers(1, 45, size=n)
        clv = np.round(mrr * np.minimum(24, tenure_mo + 6) * 0.75, 2)
        return pd.DataFrame({
            "customer_id": [f"CUST-{200+i}" for i in range(n)],
            "account_name": [f"Account_{i}" for i in range(n)],
            "mrr_usd": mrr,
            "tenure_months": tenure_mo,
            "open_tickets_30d": tickets_30d,
            "days_since_login": days_since_login,
            "clv_usd": clv,
        })

    def rule_based_lead_score(self, row: pd.Series) -> int:
        score = 15
        if row["demo_requested"] == 1: score += 35
        if row["employees"] >= 200: score += 20
        if row["site_visits"] >= 10: score += 15
        if row["est_budget_k"] >= 40: score += 15
        return min(100, score)

    def train_ml_lead_scorer(self) -> Dict[str, float]:
        features = ["employees", "site_visits", "demo_requested", "email_opens", "est_budget_k"]
        X = self.leads_df[features]
        y = self.leads_df["converted"]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=400, random_state=42))])
        pipe.fit(X_tr, y_tr)
        self.lead_model = pipe
        probs = pipe.predict_proba(X_te)[:, 1]
        preds = pipe.predict(X_te)
        self.leads_df["ml_score_prob"] = np.round(pipe.predict_proba(X)[:, 1], 4)
        self.leads_df["rule_score"] = self.leads_df.apply(self.rule_based_lead_score, axis=1)
        self.leads_df["qualified"] = (self.leads_df["ml_score_prob"] >= 0.60) | (self.leads_df["rule_score"] >= 70)
        return {"test_accuracy": round(float(accuracy_score(y_te, preds)), 4), "test_roc_auc": round(float(roc_auc_score(y_te, probs)), 4)}

    def segment_and_score_churn(self) -> pd.DataFrame:
        df = self.customers_df.copy()
        df["segment"] = np.where(df["mrr_usd"] >= 999, "Enterprise", np.where(df["mrr_usd"] >= 299, "Mid-Market", "SMB"))
        df["churn_risk"] = np.where((df["days_since_login"] > 21) | (df["open_tickets_30d"] >= 5), "HIGH", "LOW")
        df["recommended_action"] = np.where(df["churn_risk"] == "HIGH", "Schedule CSM Executive Check-in within 48h", "Quarterly Value Review")
        return df

    def draft_sales_email(self, lead_row: pd.Series) -> str:
        tier = "Enterprise AI Suite" if lead_row["employees"] >= 200 else "Growth Automation Plan"
        return (
            f"Subject: Automating Workflows at {lead_row['company']} ({tier})\n"
            f"Hi Team at {lead_row['company']},\n"
            f"We noticed your recent interest ({lead_row['site_visits']} visits) and prepared a tailored {tier} walkthrough "
            f"aligned with your ~${lead_row['est_budget_k']}k budget. Would Thursday at 10:00 AM work for a 20-min demo?"
        )

crm = CRMConnector()
ml_metrics = crm.train_ml_lead_scorer()
print("ML Lead Scoring Holdout Metrics:", ml_metrics)
print("Qualified Leads Count:", int(crm.leads_df["qualified"].sum()), "/", len(crm.leads_df))
print("\nSales Pipeline Analytics (by Stage):")
print(crm.leads_df.groupby("pipeline_stage")[["est_budget_k", "ml_score_prob"]].agg({"est_budget_k": "sum", "ml_score_prob": "mean"}).round(2).to_string())

cust_seg = crm.segment_and_score_churn()
print("\nCustomer Segmentation & Churn Risk Summary:")
print(cust_seg.groupby(["segment", "churn_risk"])[["customer_id", "mrr_usd", "clv_usd"]].agg({"customer_id": "count", "mrr_usd": "sum", "clv_usd": "mean"}).round(2).to_string())

top_lead = crm.leads_df.sort_values("ml_score_prob", ascending=False).iloc[0]
print("\nOffline Template Sales Email Draft (Top Lead):\n" + crm.draft_sales_email(top_lead))
'''))

    # PART 5 Markdown & Code: ERP Systems & Enterprise Integration
    cells.append(('markdown', r"""---
# PART 5 — ERP Systems and Enterprise Integration

### 5.1 ERP Architecture & Integration Patterns
An **Enterprise Resource Planning (ERP)** system acts as the financial and operational system of record across **Finance/Accounting**, **Procurement**, **Inventory**, **Sales/Orders**, **HR**, **Payroll**, **Manufacturing**, **Supply Chain**, and **CRM**.

**Six Core Enterprise Integration Patterns**:
1. **REST APIs**: Real-time synchronous lookups (`GET /erp/inventory/{sku}`).
2. **Webhooks**: Push notifications (`inventory.low_stock`, `invoice.paid`).
3. **Database / CDC Integration**: Read replicas or Change Data Capture for warehouse analytics.
4. **Batch Synchronization**: Nightly CSV/Parquet reconciliations for legacy systems.
5. **Event-Driven Architecture**: Decoupled message brokers (`OrderConfirmed -> ReserveStock -> CreateInvoice`).
6. **Data Mapping**: Canonical schema translation (`CRM.account_id <-> ERP.customer_code`).
"""))

    cells.append(('code', r'''"""
Part 5 Implementation: Simulated ERP Environment & Cross-Department Operations
Implements ERPConnector, InventoryManager, PurchaseOrderManager, OrderManager,
FinanceManager, and EmployeeManager.
"""
import uuid
from typing import Dict, Any, List
import pandas as pd

class InventoryManager:
    def __init__(self):
        self.stock: Dict[str, Dict[str, Any]] = {
            "SKU-LAPTOP": {"name": "Enterprise Laptop", "qty": 12, "reorder_point": 10, "unit_cost": 950.0, "unit_price": 1350.0},
            "SKU-SERVER": {"name": "Edge AI Appliance", "qty": 4, "reorder_point": 5, "unit_cost": 3200.0, "unit_price": 4800.0},
        }

    def check_stock(self, sku: str) -> int:
        return int(self.stock[sku]["qty"])

    def adjust_stock(self, sku: str, delta: int) -> int:
        new_qty = self.stock[sku]["qty"] + delta
        if new_qty < 0:
            raise ValueError(f"Insufficient inventory for {sku}: current={self.stock[sku]['qty']}, requested={abs(delta)}")
        self.stock[sku]["qty"] = new_qty
        return new_qty

    def detect_shortages(self) -> List[Dict[str, Any]]:
        return [{"sku": k, **v} for k, v in self.stock.items() if v["qty"] <= v["reorder_point"]]

class PurchaseOrderManager:
    def __init__(self):
        self.purchase_orders: Dict[str, Dict[str, Any]] = {}

    def create_po(self, supplier: str, sku: str, qty: int, unit_cost: float) -> Dict[str, Any]:
        po_id = f"PO-{uuid.uuid4().hex[:6].upper()}"
        po = {"po_id": po_id, "supplier": supplier, "sku": sku, "qty": qty, "total_cost": round(qty * unit_cost, 2), "status": "issued"}
        self.purchase_orders[po_id] = po
        return po

class OrderManager:
    def __init__(self, inventory: InventoryManager):
        self.inventory = inventory
        self.orders: Dict[str, Dict[str, Any]] = {}

    def process_sales_order(self, customer: str, sku: str, qty: int) -> Dict[str, Any]:
        self.inventory.adjust_stock(sku, -qty)
        oid = f"SO-{uuid.uuid4().hex[:6].upper()}"
        total = round(qty * self.inventory.stock[sku]["unit_price"], 2)
        order = {"order_id": oid, "customer": customer, "sku": sku, "qty": qty, "total_usd": total, "status": "confirmed"}
        self.orders[oid] = order
        return order

class FinanceManager:
    def __init__(self):
        self.invoices: Dict[str, Dict[str, Any]] = {}
        self.payments: List[Dict[str, Any]] = []

    def generate_invoice(self, order_id: str, customer: str, amount: float) -> Dict[str, Any]:
        iid = f"INV-{uuid.uuid4().hex[:6].upper()}"
        inv = {"invoice_id": iid, "order_id": order_id, "customer": customer, "amount_usd": round(amount, 2), "paid_usd": 0.0, "status": "open"}
        self.invoices[iid] = inv
        return inv

    def record_payment(self, invoice_id: str, amount: float) -> Dict[str, Any]:
        inv = self.invoices[invoice_id]
        inv["paid_usd"] = round(inv["paid_usd"] + amount, 2)
        inv["status"] = "reconciled" if inv["paid_usd"] >= inv["amount_usd"] else "partial"
        pay = {"payment_id": f"PAY-{uuid.uuid4().hex[:6].upper()}", "invoice_id": invoice_id, "amount_usd": amount}
        self.payments.append(pay)
        return pay

class EmployeeManager:
    def __init__(self):
        self.employees: Dict[str, Dict[str, Any]] = {}

    def add_employee(self, name: str, dept: str, salary_usd: float) -> str:
        eid = f"EMP-{uuid.uuid4().hex[:5].upper()}"
        self.employees[eid] = {"emp_id": eid, "name": name, "dept": dept, "salary_usd": salary_usd}
        return eid

class ERPConnector:
    def __init__(self):
        self.inventory = InventoryManager()
        self.po = PurchaseOrderManager()
        self.orders = OrderManager(self.inventory)
        self.finance = FinanceManager()
        self.hr = EmployeeManager()

    def auto_procure_shortages(self) -> List[Dict[str, Any]]:
        created = []
        for item in self.inventory.detect_shortages():
            created.append(self.po.create_po("GlobalTech Supply", item["sku"], qty=10, unit_cost=item["unit_cost"]))
        return created

    def business_report(self) -> Dict[str, Any]:
        return {
            "open_orders": len(self.orders.orders),
            "reconciled_revenue_usd": sum(i["paid_usd"] for i in self.finance.invoices.values() if i["status"] == "reconciled"),
            "pos_issued": len(self.po.purchase_orders),
            "employees": len(self.hr.employees),
        }

erp = ERPConnector()
erp.hr.add_employee("Omar Farooq", "Operations", 85000.0)
so = erp.orders.process_sales_order("Apex Corp", "SKU-LAPTOP", qty=4)  # Stock drops 12 -> 8 (below reorder 10!)
inv = erp.finance.generate_invoice(so["order_id"], so["customer"], so["total_usd"])
pay = erp.finance.record_payment(inv["invoice_id"], so["total_usd"])
shortages = erp.inventory.detect_shortages()
auto_pos = erp.auto_procure_shortages()

print("1. Sales Order Processed  :", so)
print("2. Invoice & Payment      :", inv["invoice_id"], "status=", inv["status"], "| Payment:", pay["payment_id"])
print("3. Shortages Detected     :", [s["sku"] for s in shortages])
print("4. Auto-Triggered POs     :", auto_pos)
print("5. ERP Business Report    :", erp.business_report())
'''))

    return cells
