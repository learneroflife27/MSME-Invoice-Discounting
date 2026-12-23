MSME Invoice Discounting & Credit Underwriting Engine

An end-to-end RAG & Deterministic Underwriting API built with FastAPI, MySQL, ChromaDB, LangChain, Docker, and Kubernetes to automate MSME invoice validation, duplicate-financing prevention, and credit assessment memo generation.

System Architecture

1. Deterministic Pre-Check Layer (database.py & schema.sql):
	• Connects to MySQL to enforce composite unique constraints on (supplier_gstin, buyer_gstin, invoice_number, financial_year) to prevent double-financing fraud.
	• Logs all invoice evaluations, risk scores, and audit statuses in relational tables.
2. Policy RAG Engine (rag_engine.py):
	• Indexes MSME lending credit policies (haircut percentages, anchor buyer ratings, maximum tenor limits, GST turnover ratios) into ChromaDB.
	• Retrieves exact policy clauses for each invoice request and generates structured Credit Assessment Memos (CAM) without hallucinating rules.
3. REST API & Deployment (main.py, Dockerfile, k8s-deployment.yaml):
	• Exposes /api/v1/invoice/underwrite via FastAPI with strict Pydantic validation.
	• Packaged with Docker and Kubernetes manifests for horizontal scaling during month-end MSME login spikes.

Quick Start

bash
# 1. Initialize MySQL schema
mysql -u root -p < schema.sql

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set environment variables
export OPENAI_API_KEY="your-key-here"
export MYSQL_URL="mysql+pymysql://root:password@localhost:3306/msme_underwriting"

# 4. Run FastAPI server
uvicorn main:app --reload --port 8001
Use code with caution.