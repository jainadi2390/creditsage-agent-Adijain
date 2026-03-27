"""
RetailMind Product Intelligence Agent
StyleCraft D2C Fashion Catalog Q&A — Multi-Agent System with Router Pattern
"""

import os, json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from typing import Optional

# LangChain imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_classic.memory import ConversationBufferMemory

# ─────────────────────── CONFIG ───────────────────────────────────────
load_dotenv()

# Using Google Gemini 2.0 Flash — fast, free-tier friendly, supports tool calling
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
MODEL          = "gemini-3.1-pro-preview"   # Google's most advanced reasoning model (Tier 1 required)

# ─────────────────────── DATA LOADING ─────────────────────────────────
@st.cache_data
def load_data():
    products = pd.read_csv("retailmind_products.csv")
    reviews  = pd.read_csv("retailmind_reviews.csv")
    # Ensure proper types
    for col in ["price", "cost", "avg_daily_sales", "avg_rating", "return_rate"]:
        products[col] = pd.to_numeric(products[col], errors="coerce")
    for col in ["stock_quantity", "review_count", "reorder_level"]:
        products[col] = pd.to_numeric(products[col], errors="coerce")
    reviews["rating"] = pd.to_numeric(reviews["rating"], errors="coerce")
    return products, reviews

try:
    products_df, reviews_df = load_data()
    DATA_OK = True
except Exception as e:
    DATA_OK  = False
    DATA_ERR = str(e)

# ─────────────────────── LLM HELPERS ─────────────────────────────────
def extract_text(response) -> str:
    """Gemini can return content as a list of parts or a plain string — normalise both."""
    content = response.content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()

# ─────────────────────── LLM ──────────────────────────────────────────
@st.cache_resource
def get_llm(api_key: str):
    return ChatGoogleGenerativeAI(
        model=MODEL,
        google_api_key=api_key,
        temperature=0,         # Deterministic: ensures consistent tool selection & data answers
        max_output_tokens=1500,# Enough for detailed analysis; keeps responses focused
        top_p=1.0,             # Full token distribution; precision controlled by temperature=0
    )

# ─────────────────────── TOOL 1: search_products ──────────────────────
@tool
def search_products(query: str, category: Optional[str] = None) -> str:
    """Search StyleCraft product catalog by text. Returns top 5 matching products
    with product_id, name, category, price, stock quantity, and avg rating.

    Args:
        query: Free-text search (e.g. 'blue dress', 'winter jacket', 'accessories under 1000')
        category: Optional filter — Tops, Dresses, Bottoms, Outerwear, Accessories
    """
    df = products_df.copy()
    if category and category.lower() not in ("all", "all categories", ""):
        df = df[df["category"].str.lower() == category.lower()]

    if df.empty:
        return json.dumps([])

    # Score by keyword overlap in name and category
    q_words = query.lower().split()
    df = df.copy()   # avoid SettingWithCopyWarning on filtered slice
    df["score"] = df.apply(
        lambda r: sum(w in r["product_name"].lower() for w in q_words)
                + sum(w in r["category"].lower()     for w in q_words),
        axis=1
    )
    top = df[df["score"] > 0].nlargest(5, "score")
    if top.empty:
        top = df.head(5)   # fallback: return first 5

    out = []
    for _, r in top.iterrows():
        out.append({
            "product_id":   r["product_id"],
            "product_name": r["product_name"],
            "category":     r["category"],
            "price":        f"Rs.{r['price']:,.0f}",
            "stock":        int(r["stock_quantity"]),
            "avg_rating":   round(float(r["avg_rating"]), 1),
            "return_rate":  f"{r['return_rate']*100:.0f}%",
        })
    return json.dumps(out, indent=2)

# ─────────────────────── TOOL 2: get_inventory_health ─────────────────
@tool
def get_inventory_health(product_id: str) -> str:
    """Get inventory health for a product: stock level, daily sales velocity,
    days to stockout, and status flag (Critical <7 days / Low 7-14 days / Healthy >14 days).

    Args:
        product_id: Product ID like SC001, SC012, SC027 etc.
    """
    row = products_df[products_df["product_id"] == product_id.upper()]
    if row.empty:
        return f"Product {product_id} not found in catalog."
    r = row.iloc[0]

    stock    = float(r["stock_quantity"])
    velocity = float(r["avg_daily_sales"])
    reorder  = float(r["reorder_level"])

    # Compute days to stockout — guard division by zero
    if velocity > 0:
        days_to_stockout = round(stock / velocity, 1)
    else:
        days_to_stockout = 9999   # No movement

    if days_to_stockout < 7:
        status = "CRITICAL"
    elif days_to_stockout <= 14:
        status = "LOW"
    else:
        status = "HEALTHY"

    needs_reorder = bool(stock <= reorder)

    return json.dumps({
        "product_id":         r["product_id"],
        "product_name":       r["product_name"],
        "category":           r["category"],
        "current_stock":      int(stock),
        "avg_daily_sales":    velocity,
        "days_to_stockout":   days_to_stockout if days_to_stockout < 9000 else "N/A (no sales)",
        "reorder_level":      int(reorder),
        "needs_reorder_now":  needs_reorder,
        "status":             status,
        "revenue_at_risk":    f"Rs.{stock * float(r['price']):,.0f}",
    }, indent=2)

# ─────────────────────── TOOL 3: get_pricing_analysis ─────────────────
@tool
def get_pricing_analysis(product_id: str) -> str:
    """Get pricing intelligence for a product: gross margin %, price positioning
    vs category average (Premium/Mid-Range/Budget), low-margin alert if < 20%.

    Args:
        product_id: Product ID like SC001
    """
    row = products_df[products_df["product_id"] == product_id.upper()]
    if row.empty:
        return f"Product {product_id} not found in catalog."
    r = row.iloc[0]

    price = float(r["price"])
    cost  = float(r["cost"])
    gm    = round((price - cost) / price * 100, 1)   # gross_margin = (price - cost) / price * 100

    cat_avg = products_df[products_df["category"] == r["category"]]["price"].mean()
    if price > cat_avg * 1.2:
        positioning = "Premium"
    elif price < cat_avg * 0.8:
        positioning = "Budget"
    else:
        positioning = "Mid-Range"

    low_margin      = gm < 20
    suggested_price = round(cost / (1 - 0.20)) if low_margin else None

    return json.dumps({
        "product_id":          r["product_id"],
        "product_name":        r["product_name"],
        "category":            r["category"],
        "selling_price":       f"Rs.{price:,.0f}",
        "cost_price":          f"Rs.{cost:,.0f}",
        "gross_margin_pct":    f"{gm}%",
        "category_avg_price":  f"Rs.{cat_avg:,.0f}",
        "price_positioning":   positioning,
        "low_margin_alert":    low_margin,
        "suggested_action":    (
            f"Raise price to at least Rs.{suggested_price:,} to achieve 20% margin"
            if low_margin else "Margin is healthy, no action needed"
        ),
        "return_rate":         f"{float(r['return_rate'])*100:.0f}%",
    }, indent=2)

# ─────────────────────── TOOL 4: get_review_insights ──────────────────
@tool
def get_review_insights(product_id: str) -> str:
    """Use AI to summarize customer reviews for a product. Returns average rating,
    total reviews, 2-sentence sentiment summary, top 2 positive themes, top 2 negative themes.

    Args:
        product_id: Product ID like SC001
    """
    prod_row = products_df[products_df["product_id"] == product_id.upper()]
    if prod_row.empty:
        return f"Product {product_id} not found."
    r = prod_row.iloc[0]

    rev = reviews_df[reviews_df["product_id"] == product_id.upper()]
    if rev.empty:
        return json.dumps({
            "product_id":       r["product_id"],
            "product_name":     r["product_name"],
            "avg_rating":       float(r["avg_rating"]),
            "total_reviews":    0,
            "sentiment_summary":"No reviews available for this product yet.",
            "positive_themes":  [],
            "negative_themes":  [],
        })

    review_text = "\n".join([
        f"[{row['rating']}/5] {row['review_title']}: {row['review_text']}"
        for _, row in rev.iterrows()
    ])

    # Use LLM to summarize (from session state key if set)
    llm = st.session_state.get("llm")
    if llm is None:
        return json.dumps({"error": "LLM not initialised. Enter API key first."})

    prompt = f"""Analyse these customer reviews for "{r['product_name']}" and return JSON:
{{
  "sentiment_summary": "<2 sentences on overall sentiment>",
  "positive_themes": ["theme1", "theme2"],
  "negative_themes": ["theme1", "theme2"]
}}

Reviews:
{review_text}

Return ONLY valid JSON, no other text."""

    try:
        resp    = llm.invoke(prompt)
        content = extract_text(resp)
        # Strip markdown code fences if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        analysis = json.loads(content)
    except Exception as e:
        analysis = {
            "sentiment_summary": f"Reviews show mixed feedback. (Parse error: {e})",
            "positive_themes":   ["Quality", "Design"],
            "negative_themes":   ["Value", "Sizing"],
        }

    return json.dumps({
        "product_id":       r["product_id"],
        "product_name":     r["product_name"],
        "avg_rating":       float(r["avg_rating"]),
        "total_reviews":    len(rev),
        "verified_reviews": int(rev["verified_purchase"].astype(str).str.lower().eq("true").sum()),
        **analysis,
    }, indent=2)

# ─────────────────────── TOOL 5: get_category_performance ─────────────
@tool
def get_category_performance(category: str) -> str:
    """Get aggregated metrics for a product category: total SKUs, avg rating,
    avg gross margin %, total stock, low/critical stock counts, top 3 revenue products.

    Args:
        category: Tops | Dresses | Bottoms | Outerwear | Accessories
    """
    df = products_df[products_df["category"].str.lower() == category.lower()].copy()
    if df.empty:
        return f"No products found for category '{category}'. Valid: Tops, Dresses, Bottoms, Outerwear, Accessories"

    df["margin_pct"]      = (df["price"] - df["cost"]) / df["price"] * 100
    df["daily_rev"]       = df["price"] * df["avg_daily_sales"]
    df["days_stockout"]   = df.apply(
        lambda r: r["stock_quantity"] / r["avg_daily_sales"] if r["avg_daily_sales"] > 0 else 9999,
        axis=1
    )

    critical = df[df["days_stockout"] < 7]
    low      = df[(df["days_stockout"] >= 7) & (df["days_stockout"] <= 14)]
    top3     = df.nlargest(3, "daily_rev")[["product_id", "product_name", "daily_rev"]].to_dict("records")
    for p in top3:
        p["estimated_daily_revenue"] = f"Rs.{p['daily_rev']:,.0f}"
        del p["daily_rev"]

    return json.dumps({
        "category":             category,
        "total_skus":           len(df),
        "avg_rating":           round(float(df["avg_rating"].mean()), 2),
        "avg_gross_margin_pct": f"{df['margin_pct'].mean():.1f}%",
        "total_stock_units":    int(df["stock_quantity"].sum()),
        "critical_stock_skus":  len(critical),
        "low_stock_skus":       len(low),
        "avg_return_rate":      f"{df['return_rate'].mean()*100:.1f}%",
        "top_3_by_revenue":     top3,
    }, indent=2)

# ─────────────────────── TOOL 6: generate_restock_alert ───────────────
@tool
def generate_restock_alert(threshold_days: int = 7) -> str:
    """Scan ALL products and return those at stockout risk within threshold_days,
    sorted by urgency (fewest days first). Includes estimated revenue at risk.

    Args:
        threshold_days: Days window to flag (default 7)
    """
    df = products_df.copy()
    df["days_to_stockout"] = df.apply(
        lambda r: round(r["stock_quantity"] / r["avg_daily_sales"], 1)
                  if r["avg_daily_sales"] > 0 else 9999,
        axis=1
    )
    at_risk = df[df["days_to_stockout"] <= threshold_days].sort_values("days_to_stockout")

    alerts = []
    total_rev_risk = 0
    for _, r in at_risk.iterrows():
        # Revenue at risk = price × (remaining stock + avg_daily_sales × threshold_days)
        rev = float(r["price"]) * (float(r["stock_quantity"]) + float(r["avg_daily_sales"]) * threshold_days)
        total_rev_risk += rev
        alerts.append({
            "product_id":       r["product_id"],
            "product_name":     r["product_name"],
            "category":         r["category"],
            "current_stock":    int(r["stock_quantity"]),
            "avg_daily_sales":  float(r["avg_daily_sales"]),
            "days_to_stockout": float(r["days_to_stockout"]),
            "urgency":          "CRITICAL" if r["days_to_stockout"] < 3 else "HIGH",
            "revenue_at_risk":  f"Rs.{rev:,.0f}",
        })

    return json.dumps({
        "threshold_days":       threshold_days,
        "at_risk_product_count":len(alerts),
        "total_revenue_at_risk":f"Rs.{total_rev_risk:,.0f}",
        "alerts":               alerts,
    }, indent=2)

# ─────────────────────── ROUTER (LLM-based) ───────────────────────────
ROUTE_OPTIONS = ["INVENTORY", "PRICING", "REVIEWS", "CATALOG", "GENERAL"]

def classify_intent(query: str, llm) -> str:
    """LLM-based intent router — NOT keyword matching."""
    prompt = f"""You are a query router for a retail product intelligence system.
Classify the user query into EXACTLY one category:

INVENTORY — stock levels, stockout risk, restock needs, days remaining, reorder
PRICING   — margins, costs, profitability, price tiers, gross margin, cost efficiency
REVIEWS   — customer feedback, ratings, sentiment, complaints, what customers say
CATALOG   — product search, category overview, top performers, catalog discovery
GENERAL   — greetings, meta questions about the agent, general retail knowledge

User query: "{query}"

Respond with ONLY the category name (one word). No explanation."""

    response = llm.invoke(prompt)
    intent   = extract_text(response).upper().split()[0]
    return intent if intent in ROUTE_OPTIONS else "GENERAL"

# ─────────────────────── AGENT BUILDER ────────────────────────────────
ALL_TOOLS = [
    search_products,
    get_inventory_health,
    get_pricing_analysis,
    get_review_insights,
    get_category_performance,
    generate_restock_alert,
]

SYSTEM_PROMPT = """You are the RetailMind Product Intelligence Agent for StyleCraft — a D2C fashion brand
with 30 SKUs across Tops, Dresses, Bottoms, Outerwear, and Accessories.

Your job: Help product manager Priya Mehta answer any catalog question instantly using the tools.

TOOLS AVAILABLE:
- search_products(query, category=None): Find products by text/category
- get_inventory_health(product_id): Check stock, days to stockout, status
- get_pricing_analysis(product_id): Gross margin %, pricing tier, low-margin alerts
- get_review_insights(product_id): AI-generated sentiment summary, themes
- get_category_performance(category): Category-level aggregated metrics
- generate_restock_alert(threshold_days=7): Scan all products for stockout risk

ROUTING CONTEXT: {routing_context}

RULES:
- ALWAYS use the appropriate tool(s) for data-related questions. Never guess from memory.
- For inventory queries: use get_inventory_health() or generate_restock_alert()
- For pricing queries: use get_pricing_analysis()
- For review queries: use get_review_insights()
- For catalog/search queries: use search_products() or get_category_performance()
- Be concise and data-driven. Highlight urgent issues (CRITICAL stock, low margins) clearly.
- If asked about a category, you may need to search_products first to get product IDs.
"""

def build_agent(llm, memory, routing_context: str = "") -> AgentExecutor:
    """Build a tool-calling AgentExecutor with shared memory and routing context."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT.format(routing_context=routing_context or "Answer the query using appropriate tools.")),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])
    agent = create_tool_calling_agent(llm, ALL_TOOLS, prompt)
    return AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        memory=memory,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=6,
    )

# ─────────────────────── DAILY BRIEFING ───────────────────────────────
def generate_daily_briefing(llm) -> str:
    """Auto-generate daily briefing: top 3 stockouts, worst-rated product, lowest margin."""
    df = products_df.copy()
    df["days_to_stockout"] = df.apply(
        lambda r: round(r["stock_quantity"] / r["avg_daily_sales"], 1)
                  if r["avg_daily_sales"] > 0 else 9999,
        axis=1
    )
    df["margin_pct"] = (df["price"] - df["cost"]) / df["price"] * 100

    # Top 3 critical stock
    critical = df.nsmallest(3, "days_to_stockout")
    stockout_lines = []
    for _, r in critical.iterrows():
        rev = float(r["price"]) * float(r["stock_quantity"])
        d   = r["days_to_stockout"]
        stockout_lines.append(
            f"  • {r['product_name']} ({r['product_id']}) — {d:.1f} days left, Rs.{rev:,.0f} revenue at risk"
        )

    # Worst rated
    worst = df.nsmallest(1, "avg_rating").iloc[0]
    worst_reviews = reviews_df[reviews_df["product_id"] == worst["product_id"]]
    worst_rev_text = " | ".join(worst_reviews["review_text"].head(3).tolist()) if not worst_reviews.empty else "No reviews"
    # LLM: one-line why
    why_prompt = f"""In one sentence, why are customers unhappy with "{worst['product_name']}"?
Reviews: {worst_rev_text[:400]}
One sentence only."""
    why_resp = llm.invoke(why_prompt)
    worst_line = f"  • {worst['product_name']} ({worst['product_id']}) — Rating: {worst['avg_rating']}/5 | {extract_text(why_resp)}"

    # Lowest margin (if < 25%)
    low_margin = df[df["margin_pct"] < 25].nsmallest(1, "margin_pct")
    if not low_margin.empty:
        lm = low_margin.iloc[0]
        suggested = round(float(lm["cost"]) / (1 - 0.25))
        margin_line = f"  • {lm['product_name']} ({lm['product_id']}) — Margin: {lm['margin_pct']:.1f}% → Suggest price Rs.{suggested:,} to hit 25%"
    else:
        margin_line = "  • All products above 25% margin — no pricing action needed."

    briefing = f"""**Good morning, Priya! Here is your StyleCraft Daily Briefing.**

**STOCKOUT ALERTS — Top 3 Most Urgent:**
{chr(10).join(stockout_lines)}

**QUALITY ALERT — Worst Rated Product:**
{worst_line}

**PRICING FLAG — Lowest Gross Margin:**
{margin_line}
"""
    return briefing

# ─────────────────────── CATALOG SUMMARY ──────────────────────────────
def get_catalog_summary() -> dict:
    df = products_df.copy()
    df["margin_pct"]    = (df["price"] - df["cost"]) / df["price"] * 100
    df["days_stockout"] = df.apply(
        lambda r: r["stock_quantity"] / r["avg_daily_sales"] if r["avg_daily_sales"] > 0 else 9999,
        axis=1
    )
    return {
        "total_skus":       len(df),
        "critical_skus":    int((df["days_stockout"] < 7).sum()),
        "avg_margin_pct":   round(df["margin_pct"].mean(), 1),
        "avg_rating":       round(df["avg_rating"].mean(), 2),
    }

# ─────────────────────── STREAMLIT UI ─────────────────────────────────
st.set_page_config(
    page_title="RetailMind — StyleCraft Intelligence",
    page_icon="🛍",
    layout="wide",
)

st.title("RetailMind Product Intelligence Agent")
st.caption("StyleCraft Catalog Q&A — Powered by Multi-Agent AI")

# ── Sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")
    api_key_input = st.text_input(
        "Google Gemini API Key (optional override)",
        value="",          # Never pre-fill — key comes from .env silently
        type="password",
        placeholder="Leave blank if .env is set",
        help="Set GOOGLE_API_KEY in your .env file. Only paste here if .env is not set.",
    )
    effective_key = api_key_input or GOOGLE_API_KEY  # .env key used by default

    st.divider()

    # Category filter
    st.header("Category Filter")
    category_filter = st.selectbox(
        "Scope context to category:",
        ["All Categories", "Tops", "Dresses", "Bottoms", "Outerwear", "Accessories"],
    )

    st.divider()

    # Catalog Summary — always visible
    st.header("Catalog Summary")
    if DATA_OK:
        summary = get_catalog_summary()
        col1, col2 = st.columns(2)
        col1.metric("Total SKUs",    summary["total_skus"])
        col2.metric("Critical Stock", summary["critical_skus"], delta="⚠️ Reorder needed" if summary["critical_skus"] > 0 else None)
        col1.metric("Avg Margin",    f"{summary['avg_margin_pct']}%")
        col2.metric("Avg Rating",    f"{summary['avg_rating']} / 5")
    else:
        st.error(f"Data load error: {DATA_ERR}")

    st.divider()

    # Clear Chat
    if st.button("Clear Chat & Refresh Briefing", use_container_width=True):
        for key in ["messages", "memory", "briefing_done"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

# ── Session State Init ──────────────────────────────────────────────────
if "messages"     not in st.session_state: st.session_state.messages     = []
if "memory"       not in st.session_state: st.session_state.memory       = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
if "briefing_done" not in st.session_state: st.session_state.briefing_done = False

# ── LLM Init ───────────────────────────────────────────────────────────
if not effective_key:
    st.warning("Please enter your API key in the sidebar to start.")
    st.stop()

llm = get_llm(effective_key)
st.session_state["llm"] = llm   # Make available to tools (get_review_insights uses this)

# ── Daily Briefing on Startup ───────────────────────────────────────────
if not st.session_state.briefing_done and DATA_OK:
    with st.spinner("Generating your Daily Briefing..."):
        try:
            briefing = generate_daily_briefing(llm)
            st.session_state.messages.append({"role": "assistant", "content": briefing})
            st.session_state.briefing_done = True
        except Exception as e:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"⚠️ Could not generate briefing: {e}"
            })
            st.session_state.briefing_done = True

# ── Chat Window ─────────────────────────────────────────────────────────
st.subheader("Chat with Priya's AI Assistant")

# Render conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_query = st.chat_input("Ask anything about StyleCraft's catalog...")

if user_query:
    # Add category context if filtered
    context_query = user_query
    if category_filter != "All Categories":
        context_query = f"[Category: {category_filter}] {user_query}"

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analysing..."):
            try:
                # STEP 1: LLM-based intent classification (Router Pattern)
                intent = classify_intent(user_query, llm)

                # STEP 2: Set routing context hint for agent
                routing_hints = {
                    "INVENTORY": "User is asking about inventory/stock — use get_inventory_health() or generate_restock_alert()",
                    "PRICING":   "User is asking about pricing/margins — use get_pricing_analysis()",
                    "REVIEWS":   "User is asking about reviews/sentiment — use get_review_insights()",
                    "CATALOG":   "User is asking about products/categories — use search_products() or get_category_performance()",
                    "GENERAL":   "General question — use your knowledge, but reference catalog data if relevant",
                }
                routing_context = f"Route: {intent}. {routing_hints.get(intent, '')}"

                # STEP 3: Build agent and execute
                agent_executor = build_agent(llm, st.session_state.memory, routing_context)
                result = agent_executor.invoke({"input": context_query})
                raw = result["output"]
                # Gemini sometimes returns output as a list of content parts — normalise to string
                if isinstance(raw, list):
                    response = " ".join(
                        part.get("text", str(part)) if isinstance(part, dict) else str(part)
                        for part in raw
                    ).strip()
                else:
                    response = str(raw).strip()

                # Add route badge
                response = f"*[Route: {intent}]*\n\n{response}"

            except Exception as e:
                response = f"Error processing query: {e}"

    st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()
