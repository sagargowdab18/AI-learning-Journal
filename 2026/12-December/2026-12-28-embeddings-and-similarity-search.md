# embeddings and similarity search

**Date:** 28 December 2026

**Main Concepts**  
- **Embedding**: A numeric vector that represents a piece of text, image, or other data in a way that captures its meaning. Similar items get vectors that are close together.  
- **Similarity Search**: Finding items whose embeddings are nearest to a query embedding (e.g., “most similar sentences”).  
- **Distance / Similarity Metric**: Common choices are **cosine similarity** and **Euclidean distance**.  

**How It Works**  
1. **Encode** each document (or query) with a pre‑trained model → a fixed‑size vector.  
2. **Store** all vectors in a searchable index (plain list, KD‑tree, or specialized libraries like FAISS).  
3. **Query**: encode the search string, then compute distances between the query vector and all stored vectors.  
4. **Return** the top‑k items with the smallest distance (or highest similarity).  

**Key Technical Details**  
| Aspect | Detail |
|--------|--------|
| **Embedding size** | Usually 256‑1024 dimensions; larger vectors capture more nuance but need more memory. |
| **Model types** | Word‑level (Word2Vec, GloVe), sentence‑level (Sentence‑BERT, OpenAI text‑embedding‑ada‑002), multimodal (CLIP). |
| **Similarity metric** | Cosine similarity = (A·B) / (|A||B|). Euclidean distance = √Σ(A_i‑B_i)². |
| **Index structures** | Brute‑force (small datasets), **FAISS**, **Annoy**, **HNSW** for fast approximate nearest‑neighbors. |
| **Batching** | Encode many items at once to speed up processing on GPU/CPU. |
| **Normalization** | Often vectors are L2‑normalized so that cosine similarity equals dot product. |

**Code Example (Python) – Simple similarity search with Sentence‑Transformers + FAISS**

```python
# 1️⃣ Install libraries (run once)
# pip install -U sentence-transformers faiss-cpu

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# 2️⃣ Load a small pre‑trained model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3️⃣ Sample corpus
corpus = [
    "The cat sat on the mat.",
    "A dog was barking loudly.",
    "Artificial intelligence is the future.",
    "I love eating pizza.",
    "The kitten chased a mouse."
]

# 4️⃣ Encode corpus → (N, d) matrix
embeddings = model.encode(corpus, normalize_embeddings=True)   # d = 384
embeddings = embeddings.astype('float32')

# 5️⃣ Build a FAISS index (exact search)
d = embeddings.shape[1]                     # vector dimension
index = faiss.IndexFlatIP(d)                # Inner Product = cosine after L2‑norm
index.add(embeddings)                       # store vectors

# 6️⃣ Query
query = "A small cat is playing."
q_vec = model.encode([query], normalize_embeddings=True).astype('float32')
k = 3                                       # return top‑3 results
dist, idx = index.search(q_vec, k)

# 7️⃣ Show results
print("Query:", query)
print("\nTop matches:")
for i, (score, doc_id) in enumerate(zip(dist[0], idx[0]), 1):
    print(f"{i}. ({score:.3f}) {corpus[doc_id]}")
```

**Explanation**  
1. Load a lightweight sentence‑embedding model.  
2. Convert each sentence in the corpus to a 384‑dimensional vector and **L2‑normalize** it.  
3. Build a FAISS index that uses inner‑product search (equivalent to cosine similarity for normalized vectors).  
4. Encode the query, search the index for the three nearest vectors, and print the matching sentences with their similarity scores.

**Expected Output (illustrative)**  

```
Query: A small cat is playing.

Top matches:
1. (0.923) The cat sat on the mat.
2. (0.821) The kitten chased a mouse.
3. (0.352) A dog was barking loudly.
```

(The exact scores may vary slightly depending on the model version.)

**Real‑World Applications**  
- **Search engines**: Retrieve documents, FAQs, or product descriptions that are semantically similar to a user query.  
- **Recommendation systems**: Find items (movies, songs, articles) similar to a user's liked content.  
- **Duplicate detection**: Identify near‑duplicate texts, images, or code snippets in large corpora.  
- **Chatbots & Q&A**: Match a user's question to the most relevant answer in a knowledge base.  
- **Clustering & analytics**: Group similar customer reviews or support tickets for trend analysis.  

These notes give a quick overview of embeddings and similarity search, plus a hands‑on code snippet you can run and adapt to your own data.
