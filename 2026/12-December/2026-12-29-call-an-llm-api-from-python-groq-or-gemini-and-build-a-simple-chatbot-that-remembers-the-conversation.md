# Call an LLM API from Python (Groq or Gemini) and build a simple chatbot that remembers the conversation.

**Date:** 29 December 2026

**Main concepts**  
- **LLM API** – a web service that runs a large language model (e.g., Groq, Gemini) and returns generated text.  
- **HTTP request** – Python sends a POST request with a JSON body that contains the prompt and optional parameters.  
- **API key** – secret token that authorises your calls; keep it private.  
- **Conversation memory** – keep a list of past *user* and *assistant* messages and send the whole list on every request so the model can see the context.  

**How it works**  
1. Install `requests` (or `httpx`) to make HTTP calls.  
2. Store your API key in an environment variable (e.g., `GROQ_API_KEY`).  
3. Build a list called `messages` where each entry is a dict: `{"role": "user"|"assistant", "content": "..."}`
4. On each user input:  
   - Append the new user message to `messages`.  
   - POST `messages` to the LLM endpoint.  
   - Parse the response and extract the assistant’s reply.  
   - Append the reply to `messages` so the next turn remembers it.  

**Key technical details**  

| Detail | Groq (example) | Gemini (example) |
|--------|----------------|------------------|
| Base URL | `https://api.groq.com/openai/v1/chat/completions` | `https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent` |
| Auth header | `Authorization: Bearer <API_KEY>` | `key=<API_KEY>` as query param or in header |
| Payload format | Same as OpenAI Chat API: `{model, messages, temperature, max_tokens}` | `{contents: [{role, parts: [{text}]}]}` plus optional `generationConfig` |
| Rate limits | Usually a few RPM; check docs | Depends on quota |
| Response field | `choices[0].message.content` | `candidates[0].content.parts[0].text` |

**Simple code example (Groq)**  

```python
import os, json, requests

API_KEY = os.getenv("GROQ_API_KEY")          # set this in your shell
ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "mixtral-8x7b-32768"

# keep the whole conversation
messages = [
    {"role": "system", "content": "You are a friendly assistant."}
]

def ask(user_input: str) -> str:
    # add user's turn
    messages.append({"role": "user", "content": user_input})

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 500,
    }

    resp = requests.post(
        ENDPOINT,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json=payload,
    )
    resp.raise_for_status()
    answer = resp.json()["choices"][0]["message"]["content"].strip()

    # store assistant's reply for future turns
    messages.append({"role": "assistant", "content": answer})
    return answer

# ---- demo loop ----
while True:
    user = input("You: ")
    if user.lower() in {"exit", "quit"}:
        break
    print("Bot:", ask(user))
```

**Explanation**  
- `messages` starts with a *system* prompt that sets the assistant’s behavior.  
- Each call to `ask()` adds the new user message, sends the full history, and saves the model’s reply.  
- Because the whole list is sent each time, the model “remembers” earlier turns.  

**Expected output (illustrative)**  

```
You: Hello!
Bot: Hello! How can I help you today?
You: What's the weather like in Paris?
Bot: I don't have real‑time data, but typical weather in Paris in April is mild with occasional rain.
```

The bot’s second reply can refer to the earlier greeting because the prior messages were included in the request.

**Real‑world applications**  
- Customer‑support chat widgets that keep context across multiple messages.  
- Personal assistants that track user preferences (e.g., “Remind me tomorrow”).  
- Interactive tutoring tools that build on earlier explanations.  
- Prototyping voice‑assistant back‑ends where conversation state is stored in memory or a lightweight database.  

**Tips for beginners**  
- Keep the `messages` list short (e.g., prune oldest turns) to stay under the model’s token limit.  
- Use environment variables or secret managers for API keys – never hard‑code them.  
- Test with a low `temperature` (0.0–0.3) for predictable answers; raise it for more creative output.  
- If you switch to Gemini, only the request format changes – the same memory‑list idea applies.
