import sqlite3
from pathlib import Path

DB_PATH = Path("data/telecom.db")


# ---------------------------------------------------
# Generic database connection utility
# ---------------------------------------------------
def get_connection():
    """Returns a DB connection to telecom.db"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------
# CUSTOMER DATA
# ---------------------------------------------------
def get_customer_by_email(email: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM customers
        WHERE email = ?
    """, (email,))
    result = cur.fetchone()
    conn.close()
    return result


def get_customer_by_id(customer_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM customers
        WHERE customer_id = ?
    """, (customer_id,))
    result = cur.fetchone()
    conn.close()
    return result


def get_customer_plan(customer_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT sp.*
        FROM service_plans sp
        JOIN customers c ON c.service_plan_id = sp.plan_id
        WHERE c.customer_id = ?
    """, (customer_id,))
    result = cur.fetchone()
    conn.close()
    return result


# ---------------------------------------------------
# SERVICE PLANS
# ---------------------------------------------------
def get_all_plans():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM service_plans")
    rows = cur.fetchall()
    conn.close()
    return rows


def get_plan_by_id(plan_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM service_plans
        WHERE plan_id = ?
    """, (plan_id,))
    row = cur.fetchone()
    conn.close()
    return row


# ---------------------------------------------------
# CUSTOMER USAGE (Data, Voice, SMS)
# ---------------------------------------------------
def get_usage_for_customer(customer_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM customer_usage
        WHERE customer_id = ?
    """, (customer_id,))
    row = cur.fetchone()
    conn.close()
    return row


# ---------------------------------------------------
# NETWORK INCIDENTS
# ---------------------------------------------------
def get_network_incidents(region: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM network_incidents
        WHERE region = ?
        ORDER BY reported_date DESC
    """, (region,))
    rows = cur.fetchall()
    conn.close()
    return rows


def get_incident_by_id(incident_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM network_incidents
        WHERE incident_id = ?
    """, (incident_id,))
    row = cur.fetchone()
    conn.close()
    return row


# ---------------------------------------------------
# TICKET MANAGEMENT
# ---------------------------------------------------
def create_ticket(ticket_data: dict):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO support_tickets
        (ticket_id, customer_id, category, description, status, created_at, priority)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        ticket_data["ticket_id"],
        ticket_data["customer_id"],
        ticket_data["category"],
        ticket_data["description"],
        ticket_data["status"],
        ticket_data["created_at"],
        ticket_data["priority"]
    ))

    conn.commit()
    conn.close()


def get_active_tickets():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM support_tickets
        WHERE status IN ('Open', 'Assigned', 'In Progress')
    """)
    rows = cur.fetchall()
    conn.close()
    return rows


def get_tickets_for_customer(customer_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM support_tickets
        WHERE customer_id = ?
        ORDER BY created_at DESC
    """, (customer_id,))
    rows = cur.fetchall()
    conn.close()
    return rows


# ---------------------------------------------------
# DEVICE COMPATIBILITY
# ---------------------------------------------------
def get_device_compatibility(device_make: str, device_model: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM device_compatibility
        WHERE device_make = ?
        AND device_model = ?
    """, (device_make, device_model))
    row = cur.fetchone()
    conn.close()
    return row


# ---------------------------------------------------
# COMMON NETWORK ISSUES
# ---------------------------------------------------
def get_common_issues_by_category(category: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT *
        FROM common_network_issues
        WHERE issue_category = ?
    """, (category,))
    rows = cur.fetchall()
    conn.close()
    return rows


# ---------------------------------------------------
# DEBUGGING UTIL
# ---------------------------------------------------
def test_db():
    """Return all tables — helps verify integration"""
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cur.fetchall()
        conn.close()
        return True, tables
    except Exception as e:
        return False, str(e)
