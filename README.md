
# 🤖 AI Research Assistant — Interview-Ready Practice Project

This project is designed for a 4-hour AI Research application coding assessment.

It demonstrates:

- Read and profile a supplied dataset
- Clean and normalize data
- Deterministic feature enrichment with Pandas
- LLM-based semantic enrichment
- Statistical analysis
- Interactive visualizations
- Classification
- Entity comparison
- Deterministic insights
- LLM-generated research insights
- Natural-language question answering
- A hybrid architecture that uses Python for reliable calculations and an LLM for semantic tasks

## Architecture

```text
CSV / Excel
     |
     v
Data Profiling
     |
     v
Cleaning
     |
     +----------------------+
     |                      |
     v                      v
Pandas Enrichment        LLM Enrichment
     |                      |
     +----------+-----------+
                |
                v
          Analysis / Compare
                |
                v
          AI Research Insights
                |
                v
          Natural Language Q&A
```

## Why hybrid AI?

Do not use an LLM for every operation.

Use Pandas/Python for:
- filtering
- sorting
- arithmetic
- statistics
- deterministic classification

Use the LLM for:
- semantic summaries
- qualitative research
- explaining comparisons
- identifying patterns
- natural-language Q&A

This improves reproducibility, cost and reliability.

## Project structure

```text
AI_Research_Assistant_AI/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── data/
│   └── ai_research_practice_dataset.csv
└── services/
    ├── __init__.py
    └── llm_service.py
```

## Run without AI

The application can run its core data features without an API key.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Enable the LLM

1. Copy `.env.example` to `.env`.
2. Put your approved API key into `.env`.
3. Set the model to one available to your account/assessment environment.
4. Restart Streamlit.

Example:

```text
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5-mini
```

Do not commit `.env` or expose the API key.

## What the LLM does

### 1. Semantic enrichment

For each selected practice company, the LLM generates:

- AI summary
- Business model interpretation
- Market position based on supplied data
- Growth potential
- Risk factors
- Research notes

### 2. Research insights

The LLM creates:

- Executive summary
- Key patterns
- Growth opportunities
- Potential risks
- Interesting outliers
- Follow-up research questions

### 3. Question answering

Questions that can be answered deterministically are handled by Pandas first.
Broader qualitative questions are sent to the LLM with relevant dataset context.

## Important interview explanation

If asked "Why did you use an LLM?", explain:

> I use deterministic Python and Pandas for numerical calculations, filtering and statistical analysis because those operations should be reproducible and precise. I use the LLM for semantic enrichment, summarization, qualitative pattern interpretation, comparison explanations and natural-language questions. This hybrid architecture avoids unnecessary LLM calls while still adding meaningful AI capabilities.

## Important limitation

The practice dataset is synthetic and intentionally small. In a real assessment, you should adapt the enrichment fields and analysis to the supplied dataset rather than assuming company-specific columns.

For large datasets, do not send the entire dataset blindly to an LLM. Filter/aggregate relevant records first, or introduce retrieval/chunking.

## Suggested 4-hour assessment strategy

### Hour 1
- Inspect the dataset
- Build upload/profile/cleaning
- Show enriched table

### Hour 2
- Add derived features
- Add charts
- Add classification
- Add comparison

### Hour 3
- Connect LLM
- Add semantic enrichment
- Add AI insight generation

### Hour 4
- Add Q&A
- Test edge cases
- Improve UI
- Prepare explanation and README

## Example questions

Try:

- Which company has the highest revenue?
- Which company has the highest growth?
- Which industries have the strongest growth?
- Compare VisionAI and HealthSync.
- Which companies are high growth?
- What patterns do you see in the dataset?
- Which companies appear promising based only on this data?
- What risks can you identify from the supplied data?
