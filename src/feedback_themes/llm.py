"""A minimal Groq call with strict JSON output. This project runs on Python 3.13, so it calls the
groq SDK directly instead of ai-sprint-core."""

import json
import os

from dotenv import load_dotenv

MODEL = "openai/gpt-oss-120b"


def chat_json(prompt: str, schema: dict, name: str, model: str = MODEL) -> dict:
    from groq import Groq

    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=1, timeout=60)
    resp = client.chat.completions.create(
        model=model, temperature=0, messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
    )
    return json.loads(resp.choices[0].message.content)
