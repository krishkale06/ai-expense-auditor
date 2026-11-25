from datetime import datetime
import json
import os
import time
import socket

from google import genai
from google.genai import types
import numpy as np
import pandas as pd
import streamlit as st

# Force Python sockets to use IPv4 only (fixes mobile hotspot / ISP IPv6 timeout)
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

# --- 1. PAGE CONFIGURATION & CONSTANTS ---
st.set_page_config(page_title="AI Expense Auditor", page_icon="💰", layout="wide")

FILENAME = "expenses.json"
# Tuple used because default categories are fixed and immutable
CATEGORIES = ("Food", "Travel", "Shopping", "Utilities", "Entertainment", "Other")

# Primary model first, then fallbacks if it is overloaded (503) or rate limited (429)
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.7-flash"]


# --- 2. DATA PERSISTENCE (JSON FILE HANDLING) ---
def load_expenses():
    """Loads expenses from JSON file; returns empty list if missing or blank."""
    if os.path.exists(FILENAME):
        try:
            with open(FILENAME, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, ValueError):
            return []
    return []


def save_expenses(expenses):
    """Saves the list of expense dictionaries back to the JSON file."""
    with open(FILENAME, "w") as f:
        json.dump(expenses, f, indent=4)


# --- 3. NUMPY STATISTICAL & ANOMALY ENGINE ---
def analyze_with_numpy(expenses):
    """Uses NumPy arrays to calculate summary stats and detect spending spikes."""
    if not expenses:
        return 0.0, 0.0, 0.0, []

    # Extract amounts into a NumPy array for fast vectorized math
    amounts = np.array([item["amount"] for item in expenses])

    total_spent = float(np.sum(amounts))
    avg_spent = float(np.mean(amounts))
    max_spent = float(np.max(amounts))
    std_dev = float(np.std(amounts))

    # Anomaly threshold: Any single expense > Mean + 1.5 * Standard Deviation
    threshold = avg_spent + (1.5 * std_dev)
    anomalies = [item for item in expenses if item["amount"] > threshold and len(expenses) >= 4]

    return total_spent, avg_spent, max_spent, anomalies


# --- 4. RESPONSIBLE AI ADVISOR (PRIVACY-PRESERVING) ---
def local_fallback_advice(category_totals, budget, total_spent):
    """Simple offline summary shown when every AI model is unavailable."""
    top_cat = max(category_totals, key=category_totals.get)
    share = category_totals[top_cat] / total_spent * 100
    status = "over" if total_spent > budget else "within"
    return (
        f"⚠️ AI is busy right now, so this is a local summary instead.\n\n"
        f"- You are **{status}** budget: ₹{total_spent:,.0f} spent of ₹{budget:,.0f}.\n"
        f"- Your biggest category is **{top_cat}** at {share:.0f}% of spending.\n"
        f"- Cutting 10% from {top_cat} would save about ₹{category_totals[top_cat] * 0.1:,.0f}."
    )


def get_ai_budget_advice(expenses, monthly_budget, api_key):
    """
    Anonymizes personal notes before calling Gemini API (Responsible AI)
    and returns actionable advice on where to cut spending.
    """
    if not api_key:
        return "⚠️ Please enter your Gemini API Key in the left sidebar to run the AI Audit."

    if not expenses:
        return "ℹ️ Add at least one expense before running the AI audit."

    # PRIVACY FILTER: Aggregate only category totals; strip out personal 'note' descriptions
    category_totals = {}
    for item in expenses:
        cat = item["category"]
        category_totals[cat] = category_totals.get(cat, 0.0) + item["amount"]

    total_spent = sum(category_totals.values())

    prompt = f"""
    You are a practical personal finance auditor for a college student in India (currency: INR ₹).
    Monthly Budget Limit: ₹{monthly_budget:.2f}
    Total Spent So Far: ₹{total_spent:.2f}
    Anonymized Spending by Category: {category_totals}

    Analyze this data and provide 3 concise, bulleted points:
    1. Where the user is overspending or exceeding safe budget proportions.
    2. Where there is room to cut costs with an exact rupee saving target.
    3. One healthy financial habit to maintain next month.
    Keep the tone direct, clear, and under 150 words.
    """

    last_error = None

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=30000),  # milliseconds
        )
    except Exception as e:
        return local_fallback_advice(category_totals, monthly_budget, total_spent) + f"\n\n_Details: {e}_"

    for model_name in MODELS:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return response.text
            except Exception as e:
                last_error = e
                if "503" in str(e) or "429" in str(e):
                    time.sleep(2 ** attempt)  # wait 1s, 2s, 4s then retry
                    continue
                break  # other errors (bad key, bad model): skip to next model

    return local_fallback_advice(category_totals, monthly_budget, total_spent) + f"\n\n_Details: {last_error}_"


# --- 5. STREAMLIT WEB INTERFACE ---
st.title("💰 AI-Powered Personal Finance & Spending Auditor")
st.caption("Aligned with UN SDG 1 (Financial Literacy) & SDG 8 | Built with Python, NumPy & Gemini AI")

expenses = load_expenses()

# Sidebar: Budget Settings, API Key & CSV Export
with st.sidebar:
    st.header("⚙️ Settings & Controls")
    monthly_budget = st.number_input("Monthly Budget Limit (₹)", min_value=500.0, value=6000.0, step=500.0)
    api_key = st.text_input("Gemini API Key", type="password", help="Used only for anonymized category analysis")

    st.divider()
    st.subheader("📥 Export Report")
    if expenses:
        df_export = pd.DataFrame(expenses)
        csv_data = df_export.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Expenses as CSV",
            data=csv_data,
            file_name="expense_audit_report.csv",
            mime="text/csv",
        )

# Top Row: Key Metrics powered by NumPy
total_spent, avg_spent, max_spent, anomalies = analyze_with_numpy(expenses)
remaining_budget = monthly_budget - total_spent

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Total Spent",
    f"₹{total_spent:,.2f}",
    delta=f"₹{remaining_budget:,.2f} left" if remaining_budget >= 0 else f"-₹{abs(remaining_budget):,.2f} over",
    delta_color="normal" if remaining_budget >= 0 else "inverse",
)
col2.metric("Average Transaction", f"₹{avg_spent:,.2f}")
col3.metric("Highest Single Expense", f"₹{max_spent:,.2f}")
col4.metric("Spending Spikes Flagged", f"{len(anomalies)} Alert(s)")

# Budget Warning Banner
if total_spent > monthly_budget:
    st.error(f"🚨 **Budget Exceeded!** You have spent ₹{total_spent:,.2f}, which is ₹{total_spent - monthly_budget:,.2f} above your ₹{monthly_budget:,.2f} limit.")

# Anomaly Alert Banner (NumPy Standard Deviation Check)
if anomalies:
    for a in anomalies:
        st.warning(f"📈 **Unusual Spending Spike Detected (NumPy Statistical Alert):** ₹{a['amount']:,.2f} in **{a['category']}** on {a['date']} (*{a['note']}*)")

st.divider()

# Middle Row: Left = Add Expense Form | Right = Visual Category Chart
left_col, right_col = st.columns([1, 1.5])

with left_col:
    st.subheader("➕ Log New Expense")
    with st.form("expense_form", clear_on_submit=True):
        exp_date = st.date_input("Date", value=datetime.now())
        exp_category = st.selectbox("Category", CATEGORIES)
        exp_amount = st.number_input("Amount (₹)", min_value=1.0, step=10.0)
        exp_note = st.text_input("Note (Private - Not sent to AI)", placeholder="e.g., Lunch, Bus ticket")
        submitted = st.form_submit_button("Add Expense")

        if submitted:
            new_entry = {
                "date": exp_date.strftime("%Y-%m-%d"),
                "category": exp_category,
                "amount": float(exp_amount),
                "note": exp_note.strip() if exp_note.strip() else "General",
            }
            expenses.append(new_entry)
            save_expenses(expenses)
            st.success("Expense added! Refreshing dashboard...")
            st.rerun()

with right_col:
    st.subheader("📊 Spending Breakdown by Category")
    if expenses:
        df = pd.DataFrame(expenses)
        category_chart_data = df.groupby("category")["amount"].sum()
        st.bar_chart(category_chart_data)
    else:
        st.info("No expenses recorded yet. Add one on the left!")

st.divider()

# Bottom Row: Responsible AI Financial Auditor
st.subheader("🤖 Responsible AI Budget Auditor")
st.info("🔒 **Privacy-by-Design:** Personal notes and descriptions are stripped locally. Only anonymized category totals are sent to Gemini AI.")

if st.button("✨ Generate AI Spending Audit & Cost-Cutting Plan"):
    with st.spinner("Analyzing spending patterns with Gemini AI..."):
        advice = get_ai_budget_advice(expenses, monthly_budget, api_key)
        st.markdown(advice)

# Expandable Full Transaction Ledger & Delete Option
with st.expander("📋 View / Manage All Logged Transactions"):
    if expenses:
        st.dataframe(pd.DataFrame(expenses), use_container_width=True)
        delete_idx = st.number_input("Enter Row Index to Delete (0 to N-1)", min_value=0, max_value=len(expenses) - 1, step=1)
        if st.button("Delete Selected Row"):
            removed = expenses.pop(int(delete_idx))
            save_expenses(expenses)
            st.warning(f"Deleted: {removed['category']} - ₹{removed['amount']}")
            st.rerun()