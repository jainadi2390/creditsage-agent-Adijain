# RetailMind Product Intelligence Agent

An AI-powered multi-agent system for StyleCraft — a D2C fashion brand with 30 SKUs.
Helps product manager Priya Mehta instantly answer catalog, inventory, pricing, and review questions via a conversational Streamlit interface.

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure API key
cp .env.example .env
# Open .env and paste your Gemini key: GOOGLE_API_KEY=<your-key>

# 3. Launch
python run.py
# OR
python start.py
```

App opens at http://localhost:8501

## Environment Variables

Copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
```

`.env.example` contents:

```
# Google Gemini API key — get free at https://aistudio.google.com/apikey
GOOGLE_API_KEY=
```

Never commit your `.env` file. It is listed in `.gitignore`.

## Architecture

```
User Query
    │
    ▼
LLM Router (intent classification)
    │  Returns: INVENTORY / PRICING / REVIEWS / CATALOG / GENERAL
    ▼
Tool-Calling AgentExecutor  ◄── ConversationBufferMemory (multi-turn)
    │
    ├── search_products()           — keyword search across catalog
    ├── get_inventory_health()      — days-to-stockout, Critical/Low/Healthy
    ├── get_pricing_analysis()      — gross margin %, price positioning
    ├── get_review_insights()       — LLM sentiment summary from reviews CSV
    ├── get_category_performance()  — aggregated category metrics
    └── generate_restock_alert()    — scan all products for stockout risk
```

## Key Features
- **Daily Briefing** auto-generated on startup: top 3 stockouts, worst-rated product, lowest margin
- **LLM-based Router**: classifies each query into 5 intents (not keyword matching)
- **Multi-turn memory**: conversation context preserved across questions
- **Streamlit UI**: category filter, chat window, always-visible catalog summary, clear chat

## Data Files
Place in project root:
- `retailmind_products.csv` — 30 SKUs with price, cost, stock, sales velocity
- `retailmind_reviews.csv` — 40 customer reviews linked by product_id
