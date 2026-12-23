import os
from chromadb.config import Settings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document

PERSIST_DIR = "./chroma_db"

POLICY_DOCS = [
    Document(
        page_content="Policy Rule 1 (Anchor Rating & Haircut): Invoices raised on AAA/AA rated corporate anchors qualify for up to 90% financing (10% haircut). A/BBB rated anchors qualify for up to 80% financing (20% haircut). Sub-investment grade anchors require manual credit committee approval.",
        metadata={"section": "haircut_matrix", "rule_id": "POL-01"}
    ),
    Document(
        page_content="Policy Rule 2 (Tenor & Aging): Maximum eligible invoice tenor is 90 days from invoice date. Invoices older than 30 days at submission or exceeding 90 days payment terms are ineligible for straight-through discounting.",
        metadata={"section": "tenor_limits", "rule_id": "POL-02"}
    ),
    Document(
        page_content="Policy Rule 3 (GST & Vintage): MSME supplier must have minimum 12 months GST filing vintage and declared invoice value cannot exceed 25% of trailing 12-month GST turnover.",
        metadata={"section": "gst_thresholds", "rule_id": "POL-03"}
    ),
    Document(
        page_content="Policy Rule 4 (Duplicate & Related Party Guardrail): Double-financing across platforms or invoices raised between related entities sharing the same PAN root (characters 3 to 12 of GSTIN) are strictly prohibited.",
        metadata={"section": "fraud_guardrail", "rule_id": "POL-04"}
    ),
]

_hybrid_retriever = None


def get_hybrid_retriever() -> EnsembleRetriever:
    """Initializes persistent ChromaDB + BM25 Hybrid Retriever once and caches in memory."""
    global _hybrid_retriever
    if _hybrid_retriever is not None:
        return _hybrid_retriever

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True}
    )

    client_settings = Settings(anonymized_telemetry=False)

    # Load from disk if already persisted; otherwise embed once and persist
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        vector_store = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings,
            collection_name="msme_credit_policy",
            client_settings=client_settings,
        )
    else:
        vector_store = Chroma.from_documents(
            documents=POLICY_DOCS,
            embedding=embeddings,
            persist_directory=PERSIST_DIR,
            collection_name="msme_credit_policy",
            client_settings=client_settings,
        )

    dense_retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    sparse_retriever = BM25Retriever.from_documents(POLICY_DOCS)
    sparse_retriever.k = 2

    # 50% keyword precision (BM25) + 50% semantic similarity (Chroma)
    _hybrid_retriever = EnsembleRetriever(
        retrievers=[sparse_retriever, dense_retriever],
        weights=[0.5, 0.5]
    )
    return _hybrid_retriever
