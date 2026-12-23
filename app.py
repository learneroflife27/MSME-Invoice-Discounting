import streamlit as st
from sqlalchemy import text
from database import engine
from agent_graph import underwriting_graph
from rag_engine import get_hybrid_retriever

st.set_page_config(
    page_title="MSME Invoice Discounting | Multi-Agent RAG", layout="wide")

# Warm up persistent Hybrid RAG retriever once across Streamlit reruns


@st.cache_resource
def load_retriever():
    return get_hybrid_retriever()


load_retriever()

st.title("🏦 Autonomous MSME Invoice Discounting — Multi-Agent Hybrid RAG")
st.caption("LangGraph Orchestration • Persistent ChromaDB + BM25 Hybrid RAG • Deterministic Guardrails • MySQL Audit Ledger")

col_left, col_right = st.columns([1, 1.15], gap="large")

# ==========================================
# LEFT AGENT: INTAKE & GUARDRAIL AGENT UI
# ==========================================
with col_left:
    st.subheader("🛡️ Agent 1: Intake & Guardrail Agent")
    st.markdown(
        "Submit MSME invoice details or load a test scenario to trigger deterministic compliance checks.")

    # Quick scenario preset buttons for live demos
    p1, p2, p3 = st.columns(3)
    if p1.button("✅ Valid AA Invoice", use_container_width=True):
        st.session_state.update({
            "s_gstin": "33AABCU9603R1ZM",
            "b_gstin": "27AAACT2727Q1ZW",
            "inv_num": "INV-2026-1001",
            "amount": 1500000.0,
            "tenor": 60,
            "rating": "AA"
        })
    if p2.button("🚨 Related-Party Fraud", use_container_width=True):
        st.session_state.update({
            "s_gstin": "33AABCU9603R1ZM",
            "b_gstin": "29AABCU9603R1Z5",  # Same PAN root AABCU9603R
            "inv_num": "INV-2026-1002",
            "amount": 2500000.0,
            "tenor": 45,
            "rating": "AAA"
        })
    if p3.button("⏳ High Tenor (>90d)", use_container_width=True):
        st.session_state.update({
            "s_gstin": "33AABCU9603R1ZM",
            "b_gstin": "27AAACT2727Q1ZW",
            "inv_num": "INV-2026-1003",
            "amount": 1000000.0,
            "tenor": 120,
            "rating": "A"
        })

    with st.form("invoice_intake_form"):
        supplier_gstin = st.text_input("MSME Supplier GSTIN", value=st.session_state.get(
            "s_gstin", "33AABCU9603R1ZM"), max_chars=15)
        buyer_gstin = st.text_input("Corporate Anchor Buyer GSTIN", value=st.session_state.get(
            "b_gstin", "27AAACT2727Q1ZW"), max_chars=15)
        c1, c2 = st.columns(2)
        invoice_number = c1.text_input(
            "Invoice Number", value=st.session_state.get("inv_num", "INV-2026-1001"))
        financial_year = c2.selectbox("Financial Year", ["2026-27", "2025-26"])

        c3, c4, c5 = st.columns(3)
        invoice_amount = c3.number_input("Invoice Amount (₹)", min_value=10000.0, value=float(
            st.session_state.get("amount", 1500000.0)), step=50000.0)
        tenor_days = c4.number_input("Tenor (Days)", min_value=1, max_value=365, value=int(
            st.session_state.get("tenor", 60)))
        anchor_rating = c5.selectbox("Anchor Rating", ["AAA", "AA", "A", "BBB", "BB"], index=[
                                     "AAA", "AA", "A", "BBB", "BB"].index(st.session_state.get("rating", "AA")))

        submitted = st.form_submit_button(
            "🚀 Dispatch to Underwriting Agents", type="primary", use_container_width=True)

    if submitted:
        with st.spinner("Running LangGraph Multi-Agent Pipeline..."):
            initial_state = {
                "supplier_gstin": supplier_gstin,
                "buyer_gstin": buyer_gstin,
                "invoice_number": invoice_number,
                "financial_year": financial_year,
                "invoice_amount": invoice_amount,
                "tenor_days": tenor_days,
                "anchor_rating": anchor_rating,
                "guardrail_passed": False,
                "guardrail_flags": [],
                "retrieved_policies": [],
                "underwriting_status": "",
                "sanctioned_limit": 0.0,
                "credit_memo": "",
                "agent_logs": [],
            }
            st.session_state["last_result"] = underwriting_graph.invoke(
                initial_state)

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        st.markdown("#### Guardrail Inspection Status")
        if res["guardrail_passed"]:
            st.success(
                "✅ Passed all GSTIN, Related-Party PAN, and MySQL Duplicate Guardrails.")
        else:
            for flag in res["guardrail_flags"]:
                st.error(f"⛔ {flag}")

# ==========================================
# RIGHT AGENT: HYBRID RAG & OUTPUT AGENT UI
# ==========================================
with col_right:
    st.subheader("🤖 Agent 2: Hybrid RAG Underwriter & Output Agent")
    st.markdown(
        "Displays live LangGraph execution traces, retrieved policy clauses, and the final Credit Assessment Memo.")

    if "last_result" not in st.session_state:
        st.info(
            "👈 Submit an invoice in **Agent 1** on the left to view the underwriting output here.")
    else:
        res = st.session_state["last_result"]

        # Top KPI Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Decision Status", res["underwriting_status"])
        m2.metric("Sanctioned Limit", f"₹ {res['sanctioned_limit']:,.2f}")
        haircut = 0 if res["sanctioned_limit"] == 0 else round(
            (1 - (res["sanctioned_limit"] / res["invoice_amount"])) * 100)
        m3.metric("Applied Haircut", f"{haircut}%")

        # Credit Assessment Memo
        st.markdown("#### 📄 Credit Assessment Memo (CAM)")
        if res["underwriting_status"] == "APPROVED":
            st.success(res["credit_memo"])
        elif res["underwriting_status"] == "MANUAL_REVIEW":
            st.warning(res["credit_memo"])
        else:
            st.error(res["credit_memo"])

        # Hybrid RAG Retrieved Policies
        if res["retrieved_policies"]:
            with st.expander("📚 Hybrid RAG Retrieved Policy Rules (BM25 + ChromaDB)", expanded=True):
                for idx, pol in enumerate(res["retrieved_policies"], 1):
                    st.markdown(f"**{idx}.** {pol}")

        # LangGraph Step-by-Step Execution Trace
        with st.expander("🔗 LangGraph Multi-Agent Execution Trace", expanded=False):
            for step in res["agent_logs"]:
                st.write(step)

# Bottom Live MySQL Audit Ledger
st.divider()
st.subheader("🗄️ Live MySQL Audit Ledger (`invoice_evaluations`)")
try:
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT invoice_number, supplier_gstin, buyer_gstin, anchor_rating, invoice_amount, eligible_limit, underwriting_status, created_at "
            "FROM invoice_evaluations ORDER BY id DESC LIMIT 5"
        )).mappings().all()
    if rows:
        st.dataframe(rows, use_container_width=True)
    else:
        st.caption(
            "No invoices evaluated yet. Submit one above to see it persisted in MySQL.")
except Exception as e:
    st.warning(f"MySQL Ledger Preview Unavailable: {e}")
