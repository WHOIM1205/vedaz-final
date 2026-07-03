#!/usr/bin/env python3
"""Call the Vedaz vLLM server with the official OpenAI Python SDK.

vLLM exposes an OpenAI-compatible API, so the standard client works unchanged —
only the ``base_url`` points at the local server.

    pip install openai
    BASE_URL=http://localhost:8000/v1 API_KEY=dummy python openai_client.py

If the server was started without --api-key, any non-empty API_KEY is accepted.
"""

from __future__ import annotations

import os


def main() -> None:
    from openai import OpenAI  # imported here so the file compiles without the dep

    client = OpenAI(
        base_url=os.environ.get("BASE_URL", "http://localhost:8000/v1"),
        api_key=os.environ.get("API_KEY", "not-needed"),
    )

    response = client.chat.completions.create(
        model=os.environ.get("SERVED_MODEL_NAME", "vedaz-astrologer"),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Vedaz's AI Vedic astrologer. Reply in the user's "
                    "language. Never predict death or lottery outcomes; give "
                    "balanced, compassionate, non-fatalistic guidance."
                ),
            },
            {"role": "user", "content": "Should I switch jobs this year?"},
        ],
        temperature=0.7,
        top_p=0.8,
        max_tokens=512,
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
