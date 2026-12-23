import os
import re
from typing import TypedDict, List, Literal
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from database import check_duplicate_invoice, log_underwriting_decision
from rag_engine import get_hybrid_retriever


class UnderwritingState(TypedDict):
    # Inputs
    supplier_gstin: str
    buyer_gstin: str
    invoice_number: str
    financial_year: str
    invoice_amount: float
    tenor_days: int
    anchor_rating: str
    # Agent Trace & Guardrails
    guardrail_passed: bool
    guardrail_flags: List[str]
    retrieved_policies: List[str]
    underwriting_status: str
    sanctioned_limit: float
    credit_memo: str
    agent_logs: List[str]


GSTIN_REGEX = r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$"


def intake_guardrail_agent(state: UnderwritingState) -> UnderwritingState:
    """Agent 1: Deterministic Regulatory, Fraud & MySQL Duplicate Guardrails."""
    flags = []
    logs = list(state.get("agent_logs", []))
    logs.append(
        "🛡️ [Intake Guardrail Agent] Validating GSTIN structure, related-party PAN, and MySQL history...")

    s_gstin = state["supplier_gstin"].strip().upper()
    b_gstin = state["buyer_gstin"].strip().upper()

    if not re.match(GSTIN_REGEX, s_gstin):
        flags.append(f"Invalid Supplier GSTIN format: {s_gstin}")
    if not re.match(GSTIN_REGEX, b_gstin):
        flags.append(f"Invalid Buyer GSTIN format: {b_gstin}")

    # Related-party check: characters 3-12 of GSTIN represent the entity PAN
    if len(s_gstin) == 15 and len(b_gstin) == 15 and s_gstin[2:12] == b_gstin[2:12]:
        flags.append(
            "Fraud Alert: Related-party transaction detected (Supplier & Buyer share same PAN).")

    if check_duplicate_invoice(s_gstin, b_gstin, state["invoice_number"], state["financial_year"]):
        flags.append(
            f"Duplicate Financing Blocked: Invoice {state['invoice_number']} already exists in MySQL.")

    if flags:
        logs.append(
            f"⛔ [Intake Guardrail Agent] Blocked request with {len(flags)} violation(s).")
        return {
            "guardrail_passed": False,
            "guardrail_flags": flags,
            "underwriting_status": "REJECTED_DUPLICATE" if any("Duplicate" in f for f in flags) else "REJECTED_POLICY",
            "sanctioned_limit": 0.0,
            "credit_memo": "UNDERWRITING HALTED BY GUARDRAIL:\n" + "\n".join(f"- {f}" for f in flags),
            "agent_logs": logs,
        }

    logs.append(
        "✅ [Intake Guardrail Agent] All deterministic pre-checks passed.")
    return {"guardrail_passed": True, "guardrail_flags": [], "agent_logs": logs}


def route_after_guardrail(state: UnderwritingState) -> Literal["underwriter_agent", "output_auditor"]:
    return "underwriter_agent" if state["guardrail_passed"] else "output_auditor"


def hybrid_rag_underwriter_agent(state: UnderwritingState) -> UnderwritingState:
    """Agent 2: Hybrid RAG Retrieval + Deterministic Haircut + Credit Memo Synthesis."""
    logs = list(state["agent_logs"])
    logs.append(
        "🔍 [Hybrid RAG Underwriter Agent] Querying BM25 + ChromaDB persistent policy store...")

    retriever = get_hybrid_retriever()
    rating = state["anchor_rating"].strip().upper()
    tenor = state["tenor_days"]
    amount = state["invoice_amount"]

    query = f"Anchor rating {rating} haircut percentage and maximum tenor {tenor} days policy"
    docs = retriever.invoke(query)
    # Deduplicate retrieved chunks while preserving order
    unique_policies = list(dict.fromkeys([d.page_content for d in docs]))
    logs.append(
        f"📚 [Hybrid RAG Underwriter Agent] Retrieved {len(unique_policies)} relevant policy rules.")

    # Deterministic Haircut Calculation
    if tenor > 90:
        status = "REJECTED_POLICY"
        limit = 0.0
    elif rating in {"AAA", "AA"}:
        status = "APPROVED"
        limit = round(amount * 0.90, 2)
    elif rating in {"A", "BBB"}:
        status = "APPROVED"
        limit = round(amount * 0.80, 2)
    else:
        status = "MANUAL_REVIEW"
        limit = 0.0

    # Generate Credit Assessment Memo (with local fallback if API key is absent)
    if os.getenv("OPENAI_API_KEY"):
        llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
        prompt = (
            f"You are a Senior MSME Credit Underwriter. Draft a crisp 3-bullet Credit Assessment Memo.\n"
            f"Supplier GSTIN: {state['supplier_gstin']} | Anchor Rating: {rating} | "
            f"Invoice: INR {amount:,.2f} | Tenor: {tenor} days\n"
            f"Decision: {status} | Sanctioned Limit: INR {limit:,.2f}\n"
            f"Retrieved Credit Policies:\n" + "\n".join(unique_policies)
        )
        memo = llm.invoke(prompt).content
    else:
        memo = (
            f"**Credit Assessment Memo (Deterministic Policy Mode)**\n"
            f"- **Decision & Limit:** `{status}` — Sanctioned Limit of **INR {limit:,.2f}** against invoice value **INR {amount:,.2f}**.\n"
            f"- **Anchor & Tenor Check:** Anchor rating `{rating}` and `{tenor}-day` tenor evaluated against retrieved RBI/NBFC credit guidelines.\n"
            f"- **Policy Basis:** {unique_policies[0]}"
        )

    logs.append(
        f"✍️ [Hybrid RAG Underwriter Agent] Drafted Credit Assessment Memo ({status}).")
    return {
        "retrieved_policies": unique_policies,
        "underwriting_status": status,
        "sanctioned_limit": limit,
        "credit_memo": memo,
        "agent_logs": logs,
    }


def output_guardrail_auditor(state: UnderwritingState) -> UnderwritingState:
    """Agent 3: Output Sanitization, Limit Cap Verification & MySQL Persistence."""
    logs = list(state["agent_logs"])
    limit = state["sanctioned_limit"]
    amount = state["invoice_amount"]

    # Hard output guardrail: limit can never exceed 90% of invoice amount
    if limit > amount * 0.90:
        limit = round(amount * 0.90, 2)
        logs.append(
            "⚠️ [Output Guardrail Auditor] Capped sanctioned limit to 90% regulatory ceiling.")

    if state["guardrail_passed"]:
        db_record = {
            "supplier_gstin": state["supplier_gstin"].upper(),
            "buyer_gstin": state["buyer_gstin"].upper(),
            "invoice_number": state["invoice_number"].upper(),
            "financial_year": state["financial_year"],
            "invoice_amount": amount,
            "tenor_days": state["tenor_days"],
            "anchor_rating": state["anchor_rating"].upper(),
            "eligible_limit": limit,
            "underwriting_status": state["underwriting_status"],
            "credit_memo": state["credit_memo"],
        }
        log_underwriting_decision(db_record)
        logs.append(
            "💾 [Output Guardrail Auditor] Logged audit record to MySQL `invoice_evaluations`.")
    else:
        logs.append(
            "🔒 [Output Guardrail Auditor] Skipped DB insert due to Intake Guardrail rejection.")

    return {"sanctioned_limit": limit, "agent_logs": logs}


# Compile LangGraph Workflow
workflow = StateGraph(UnderwritingState)
workflow.add_node("intake_guardrail", intake_guardrail_agent)
workflow.add_node("underwriter_agent", hybrid_rag_underwriter_agent)
workflow.add_node("output_auditor", output_guardrail_auditor)

workflow.set_entry_point("intake_guardrail")
workflow.add_conditional_edges("intake_guardrail", route_after_guardrail, {
    "underwriter_agent": "underwriter_agent",
    "output_auditor": "output_auditor",
})
workflow.add_edge("underwriter_agent", "output_auditor")
workflow.add_edge("output_auditor", END)

underwriting_graph = workflow.compile()
