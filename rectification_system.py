from dotenv import load_dotenv
from litellm import completion
import os

load_dotenv()

def run(ai_generated_content: str, source_text: str) -> str:
    """
    Rectify AI-generated article by comparing it with source text.
    """

    prompt = f"""
You are an ultra-precise editor.

STRICT RULES:
- Compare the AI article with the SOURCE article.
- Fix ONLY factual inaccuracies.
- KEEP correct sentences identical.
- DO NOT rewrite or paraphrase ANYTHING unless needed to fix a fact.
- Maintain the original tone, flow, style, and ordering.

SOURCE ARTICLE:
{source_text}

AI-GENERATED ARTICLE:
{ai_generated_content}

Now output ONLY the corrected AI article:
"""

    response = completion(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        api_key=os.getenv("LLM_API_KEY"),
        api_base=os.getenv("LLM_API_BASE")
    )

    return response.choices[0].message.content.strip()
