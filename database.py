import os
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.engine import make_url

MYSQL_URL = os.getenv(
    "MYSQL_URL", "mysql+pymysql://root:$learnerOFLIFE2027@127.0.0.1:3306/msme_underwriting")


def init_database():
    url = make_url(MYSQL_URL)
    db_name = url.database

    server_url = url.set(database="")
    server_engine = create_engine(server_url)

    with server_engine.begin() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {db_name}"))
    server_engine.dispose()

    target_engine = create_engine(MYSQL_URL, pool_pre_ping=True)
    with target_engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS invoice_evaluations (
                id INT AUTO_INCREMENT PRIMARY KEY,
                supplier_gstin VARCHAR(15) NOT NULL,
                buyer_gstin VARCHAR(15) NOT NULL,
                invoice_number VARCHAR(50) NOT NULL,
                financial_year VARCHAR(10) NOT NULL,
                invoice_amount DECIMAL(15, 2) NOT NULL,
                tenor_days INT NOT NULL,
                anchor_rating VARCHAR(10) NOT NULL,
                eligible_limit DECIMAL(15, 2) NOT NULL,
                underwriting_status ENUM('APPROVED', 'REJECTED_DUPLICATE', 'REJECTED_POLICY', 'MANUAL_REVIEW') NOT NULL,
                credit_memo TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uq_invoice_identity (supplier_gstin, buyer_gstin, invoice_number, financial_year),
                INDEX idx_supplier_gstin (supplier_gstin),
                INDEX idx_status (underwriting_status)
            )
        """))
    return target_engine


engine = init_database()


def check_duplicate_invoice(supplier_gstin: str, buyer_gstin: str, invoice_number: str, financial_year: str) -> bool:
    query = text("""
        SELECT COUNT(1) FROM invoice_evaluations
        WHERE supplier_gstin = :s_gstin
          AND buyer_gstin = :b_gstin
          AND invoice_number = :inv_num
          AND financial_year = :fy
    """)
    with engine.connect() as conn:
        count = conn.execute(query, {
            "s_gstin": supplier_gstin.upper(),
            "b_gstin": buyer_gstin.upper(),
            "inv_num": invoice_number.upper(),
            "fy": financial_year
        }).scalar()
        return count > 0


def log_underwriting_decision(record: dict) -> bool:
    insert_sql = text("""
        INSERT INTO invoice_evaluations (
            supplier_gstin, buyer_gstin, invoice_number, financial_year,
            invoice_amount, tenor_days, anchor_rating, eligible_limit,
            underwriting_status, credit_memo
        ) VALUES (
            :supplier_gstin, :buyer_gstin, :invoice_number, :financial_year,
            :invoice_amount, :tenor_days, :anchor_rating, :eligible_limit,
            :underwriting_status, :credit_memo
        )
    """)
    try:
        with engine.begin() as conn:
            conn.execute(insert_sql, record)
        return True
    except IntegrityError:
        return False
