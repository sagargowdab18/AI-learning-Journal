# LLMs, tokens, context windows, temperature and transformers

**Date:** 26 December 2026

**Main concepts**

| Concept | Simple explanation |
|---------|--------------------|
| **LLM (Large Language Model)** | A neural network trained on huge text data to predict the next word (or token). |
| **Token** | The smallest piece the model works with – could be a word, sub‑word, or character. |
| **Context window** | The fixed number of recent tokens the model can “see” at once (e.g., 4 k tokens). Anything beyond is invisible. |
| **Temperature** | A number that controls randomness when generating text. Low (≈0.2) → deterministic; high (≈1.0) → more diverse. |
| **Transformer** | The architecture behind most modern LLMs; uses self‑attention to mix information from all positions in the context window. |

---

### How it works (high‑level)

1. **Input text → tokenisation**  
   The raw string is split into tokens using a vocabulary (e.g., BPE).  
2. **Tokens → embedding**  
   Each token gets a vector (embedding) that the model can process.  
3. **Transformer layers**  
   *Self‑attention* lets each token look at every other token in the context window, weighting them by relevance.  
   The output passes through feed‑forward networks and layer‑norm, repeated many times.  
4. **Logits → probability distribution**  
   The final vectors are turned into scores (logits) for every possible next token.  
5. **Sampling**  
   A token is chosen from the distribution. The **temperature** scales the logits before sampling:  

   \[
   \text{scaled\_logits} = \frac{\text{logits}}{T}
   \]

   where \(T\) = temperature.  
6. **Repeat**  
   The chosen token is appended to the context and the process repeats until an end‑of‑text token or a length limit is reached.

---

### Key technical details

- **Self‑attention formula**:  

  \[
  \text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
  \]

  *Q, K, V* are linear projections of the same input; \(d_k\) is the key dimension.
- **Multi‑head attention** splits the vectors into several “heads” so the model can attend to different patterns simultaneously.
- **Positional encoding** adds information about token order because attention itself is order‑agnostic.
- **Context window size** is a hard limit (e.g., 2 048, 4 096, 8 192 tokens). Larger windows need more memory and compute.
- **Temperature effect**:  
  - \(T<1\) sharpens the distribution → more likely to pick the highest‑probability token.  
  - \(T>1\) flattens the distribution → more variety, but also more mistakes.

---

### Short code example (Python, Hugging Face 🤗 Transformers)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "gpt2"                     # small, easy to run
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

prompt = "The quick brown fox"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids

# generate with temperature = 0.7 and max 20 new tokens
output = model.generate(
    input_ids,
    max_new_tokens=20,
    temperature=0.7,
    do_sample=True,          # needed to apply temperature
    top_p=0.9,               # optional nucleus sampling
    pad_token_id=tokenizer.eos_token_id
)

generated = tokenizer.decode(output[0], skip_special_tokens=True)
print(generated)
```

**Explanation**

1. Load a pre‑trained GPT‑2 model and its tokenizer.  
2. Convert the prompt into token IDs.  
3. Call `generate`:
   - `max_new_tokens` limits the length of the continuation.  
   - `temperature=0.7` makes the output a bit creative but still coherent.  
   - `do_sample=True` tells the model to sample (instead of greedy).  
   - `top_p=0.9` keeps only the top‑90 % probability mass (nucleus sampling).  

**Typical expected output** (your result will vary because of sampling):

```
The quick brown fox jumps over the lazy dog, and then it...
```

---

### Real‑world applications

| Application | Why LLMs help |
|-------------|----------------|
| **Chatbots / virtual assistants** | Generate natural, context‑aware replies on the fly. |
| **Content creation** (articles, code, marketing copy) | Produce drafts quickly; temperature tunes creativity. |
| **Summarisation & translation** | Model reads a long passage (within its context window) and rewrites it concisely or in another language. |
| **Search & question answering** | Encode queries and documents as tokens; self‑attention finds relevant information. |
| **Code completion** (e.g., Copilot) | Predict next tokens in source code, respecting programming syntax. |
| **Data annotation & labeling** | Auto‑generate labels or explanations for large datasets. |

*Tip for beginners*: start with a small model (GPT‑2, LLaMA‑7B) to understand tokenisation, context length, and temperature before moving to larger, more expensive models. Happy exploring!
