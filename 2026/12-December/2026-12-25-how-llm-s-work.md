# How LLM's work

**Date:** 25 December 2026

**Main Concepts**  
- **LLM (Large Language Model)**: a neural network trained on huge text data to predict the next word.  
- **Tokens**: pieces of text (words, sub‑words, characters) the model processes.  
- **Pre‑training**: learning language patterns from raw text without labels.  
- **Fine‑tuning / Prompting**: adapting the model to a specific task or giving it a task description at run‑time.  

**How It Works**  
1. **Tokenize** the input text → sequence of token IDs.  
2. Feed the IDs into the model’s **transformer layers** (self‑attention + feed‑forward).  
3. Each layer mixes information from all positions, letting the model “pay attention” to relevant words.  
4. The final layer outputs a **probability distribution** over the vocabulary for the next token.  
5. Sample or pick the highest‑probability token, append it, and repeat until a stop condition (e.g., end‑of‑sentence token) is met.  

**Key Technical Details**  
| Aspect | What It Means |
|--------|---------------|
| **Transformer architecture** | Uses self‑attention to relate every token to every other token, enabling long‑range context. |
| **Self‑attention** | Computes weighted sums of token representations; weights are learned scores (the “attention scores”). |
| **Positional encoding** | Adds information about token order because attention alone is order‑agnostic. |
| **Training objective** | Usually **next‑token prediction** (causal LM) or **masked token prediction** (BERT‑style). |
| **Scale** | Billions of parameters → more capacity to store linguistic knowledge, but also higher compute & memory needs. |
| **Inference tricks** | *Greedy decoding*, *beam search*, *top‑k / top‑p sampling* to control output quality and diversity. |

**Short Code Example (Python, Hugging Face Transformers)**  

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load a small open‑source LLM
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

prompt = "The quick brown fox"
inputs = tokenizer(prompt, return_tensors="pt")

# Generate up to 10 new tokens
output_ids = model.generate(**inputs, max_new_tokens=10, do_sample=True, top_p=0.9)

print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

**Explanation**  
- `AutoTokenizer` turns the prompt into token IDs.  
- `AutoModelForCausalLM` loads the pretrained language model.  
- `model.generate` runs the forward pass repeatedly, sampling the next token until 10 new tokens are produced.  
- `decode` converts the final token IDs back to readable text.

**Typical Output (will vary because of sampling)**  
```
The quick brown fox jumps over the lazy dog while the sun
```

**Real‑World Applications**  
- **Chatbots & virtual assistants** – answering questions, holding conversations.  
- **Content creation** – drafting articles, code, marketing copy.  
- **Summarization** – turning long documents into concise summaries.  
- **Translation** – converting text from one language to another.  
- **Coding assistants** – generating code snippets or explaining code.  
- **Search & retrieval** – re‑ranking results or generating natural‑language answers from databases.  

These notes give a high‑level picture of what LLMs are, how they operate, the core technical ideas, a tiny runnable example, and where they’re used today.
