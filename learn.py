"""Generate learning notes for a topic and save them as 2026/12-December/date-topic.md style files."""
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

PROMPT = """Write concise Markdown learning notes for a beginner on the topic below.
Include: main concepts, how it works, key technical details, a short code example
with explanation and expected output (only if useful), and real-world applications.
Use simple English. Do not add a title or date.
Topic: """


def generate(topic):
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        json={
            "model": os.environ["GROQ_MODEL"],
            "messages": [{"role": "user", "content": PROMPT + topic}],
        },
        timeout=120,
    )
    if not response.ok:
        raise SystemExit(f"API error {response.status_code}: {response.text}")
    return response.json()["choices"][0]["message"]["content"].strip()


def save(topic, notes):
    today = datetime.now(ZoneInfo("Asia/Kolkata"))
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-") or "notes"
    folder = Path(today.strftime("%Y/%m-%B"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{today:%Y-%m-%d}-{slug}.md"
    if path.exists():  # never overwrite earlier notes
        path = folder / f"{today:%Y-%m-%d}-{slug}-{today:%H%M%S}.md"
    path.write_text(f"# {topic}\n\n**Date:** {today:%d %B %Y}\n\n{notes}\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    topic = os.environ["TOPIC"].strip()
    if not topic:
        raise SystemExit("Topic is empty")
    print("Saved", save(topic, generate(topic)))
