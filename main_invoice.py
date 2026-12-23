from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent_graph import underwriting_graph

app = FastAPI(
    title="MSME Invoice Discounting & Hybrid RAG LangGraph API", version="2.0.0")


class InvoiceUnderwriteRequest(BaseModel):
    supplier_gstin: str = Field(..., min_length=15,
                                max_length=15, example="33AABCU9603R1ZM")
    buyer_gstin: str = Field(..., min_length=15,
                             max_length=15, example="27AAACT2727Q1ZW")
    invoice_number: str = Field(..., example="INV-2026-0891")
    financial_year: str = Field(..., example="2026-27")
    invoice_amount: float = Field(..., gt=0, example=1500000.0)
    tenor_days: int = Field(..., gt=0, example=60)
    anchor_rating: str = Field(..., example="AA")


@app.post("/api/v1/invoice/underwrite")
async def underwrite_invoice(req: InvoiceUnderwriteRequest):
    initial_state = {
        **req.model_dump(),
        "guardrail_passed": False,
        "guardrail_flags": [],
        "retrieved_policies": [],
        "underwriting_status": "",
        "sanctioned_limit": 0.0,
        "credit_memo": "",
        "agent_logs": [],
    }
    result = underwriting_graph.invoke(initial_state)

    if any("Duplicate" in f for f in result["guardrail_flags"]):
        raise HTTPException(
            status_code=409, detail=result["guardrail_flags"][0])

    return {
        "invoice_number": req.invoice_number.upper(),
        "guardrail_passed": result["guardrail_passed"],
        "underwriting_status": result["underwriting_status"],
        "sanctioned_limit_inr": result["sanctioned_limit"],
        "retrieved_policies": result["retrieved_policies"],
        "credit_assessment_memo": result["credit_memo"],
        "agent_execution_trace": result["agent_logs"],
    }
