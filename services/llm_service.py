
import json
import os
from typing import Any, Dict

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def llm_available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY")) and OpenAI is not None


def _client():
    if not llm_available():
        raise RuntimeError(
            "LLM is not configured. Install openai and set OPENAI_API_KEY."
        )
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def _model() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-5-mini")


def _response_text(response) -> str:
    # Current OpenAI Python SDK exposes output_text for Responses API.
    text = getattr(response, "output_text", None)
    if text:
        return text.strip()

    # Conservative fallback for SDK variants.
    try:
        parts = []
        for item in response.output:
            for content in getattr(item, "content", []):
                value = getattr(content, "text", None)
                if value:
                    parts.append(value)
        return "\n".join(parts).strip()
    except Exception:
        return str(response)


def _json_from_text(text: str) -> Dict[str, Any]:
    cleaned = text.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise


def generate_enrichment(record: Dict[str, Any]) -> Dict[str, Any]:
    prompt = f"""
You are a business research analyst.

Analyze this company record. Use ONLY the information provided.
Do not invent facts, external statistics, customers, competitors, funding
events, or market-share numbers.

Company record:
{json.dumps(record, indent=2, default=str)}

Return valid JSON with exactly these keys:
summary
business_model
market_position
growth_potential
risk_factors
research_notes

Rules:
- Keep each field concise.
- Clearly label uncertainty when the source data is insufficient.
- growth_potential should be one of: High, Medium, Low, Unclear.
"""

    response = _client().responses.create(
        model=_model(),
        instructions=(
            "You are a careful research analyst. "
            "Never fabricate information."
        ),
        input=prompt,
    )

    text = _response_text(response)

    try:
        return _json_from_text(text)
    except Exception:
        return {
            "summary": text,
            "business_model": "Not reliably determined from supplied data.",
            "market_position": "Not reliably determined from supplied data.",
            "growth_potential": "Unclear",
            "risk_factors": "Insufficient source information.",
            "research_notes": "LLM returned non-JSON text.",
        }


def generate_insights(csv_text: str) -> str:
    prompt = f"""
Analyze the following structured dataset as a research analyst.

Dataset:
{csv_text}

Generate a concise research report with these sections:
## Executive Summary
## Key Patterns
## Growth Opportunities
## Potential Risks
## Interesting Outliers
## Recommended Follow-up Questions

Use only the dataset. Distinguish observations from interpretations.
Do not invent external facts.
Include numbers from the dataset where useful.
"""

    response = _client().responses.create(
        model=_model(),
        instructions=(
            "You are a rigorous data research analyst. "
            "Base conclusions on the supplied dataset only."
        ),
        input=prompt,
    )
    return _response_text(response)


def answer_research_question(question: str, context: Any) -> str:
    if isinstance(context, dict):
        context_text = json.dumps(context, indent=2, default=str)
    else:
        context_text = str(context)

    prompt = f"""
Answer the user's research question using the supplied dataset/context.

User question:
{question}

Dataset/context:
{context_text}

Rules:
1. Use only the supplied data.
2. Do not invent missing facts.
3. If the data cannot answer the question, say so clearly.
4. For numerical claims, preserve the dataset's values.
5. Explain reasoning briefly.
6. If the question asks for a recommendation, identify the criteria used.
"""

    response = _client().responses.create(
        model=_model(),
        instructions=(
            "You are an evidence-based research assistant. "
            "Never fabricate facts."
        ),
        input=prompt,
    )
    return _response_text(response)
