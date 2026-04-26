# 🛠️ ITSM RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot for IT Support — built to demonstrate end-to-end RAG system design for enterprise ITSM use cases.

> Built with **LangChain (LCEL)**, **ChromaDB**, **FastEmbed**, and **Groq** (Llama 3.3).

---

## 🎯 Why This Project

Most IT helpdesks lose hours answering repeated "how do I..." questions that already exist in documentation. This RAG assistant retrieves relevant passages from 22+ ITIL/infrastructure topics and generates precise answers with **source citations** — refusing to hallucinate when the information isn't in its knowledge base.

This project mirrors the kind of agentic ITSM automation patterns I work on professionally as a GenAI Engineer at Cognizant.

---

## 🏗️ Architecture
User Query
│
▼
┌───────────────────────────────┐
│  FastEmbed (BGE-small ONNX)   │  ← lightweight, no PyTorch
└───────────────┬───────────────┘
│ embedding vector
▼
┌───────────────────────────────┐
│  ChromaDB Vector Search       │  top-k=4 retrieval
└───────────────┬───────────────┘
│ relevant chunks
▼
┌───────────────────────────────┐
│  Llama 3.3 70B (via Groq)     │  context + question → answer
└───────────────┬───────────────┘
▼
Answer + Source Citations

---

## 🧩 Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | LangChain (LCEL) | Modern composable pipeline (LangChain 0.3+) |
| Vector DB | ChromaDB | Free, local, persistent |
| Embeddings | FastEmbed (ONNX) | 60% lighter than PyTorch-based alternatives |
| LLM | Llama 3.3 70B via Groq | Free tier, very fast (200+ tok/s) |
| UI | Streamlit | Instant chat interface |
| Data Source | Wikipedia (22 IT topics) | Reliable, swappable for any LangChain loader |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or 3.12 (avoid 3.13/3.14 — ML library wheels not yet available)
- A free [Groq API key](https://console.groq.com)

### Setup

```bash
# Clone the repository
git clone https://github.com/SwapnilRitundmokashi/itsm-rag-assistant.git
cd itsm-rag-assistant

# Create and activate virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Add your Groq API key
cp .env.example .env
# Edit .env and paste your GROQ_API_KEY

# Build the vector database (takes ~5-10 minutes)
python src/ingest.py

# Run the app
streamlit run app.py --server.fileWatcherType=none
```

Open http://localhost:8501 in your browser.

### Try These Queries

- *What is ITIL?*
- *What is incident management?*
- *What does Veeam do?*
- *What is a network switch?*
- *Explain VPN*

---

## 💡 Key Design Decisions

**LCEL over RetrievalQA.** Built using LangChain Expression Language (LCEL) — the modern composable pattern that replaced legacy `RetrievalQA` chains in LangChain 0.3+. LCEL provides explicit pipeline composition, native streaming support, and better observability for production deployments.

**FastEmbed over HuggingFaceEmbeddings.** Switched from PyTorch-based `HuggingFaceEmbeddings` to ONNX-based `FastEmbedEmbeddings` to eliminate PyTorch's ~1.5GB memory footprint and enable execution on resource-constrained machines, with comparable embedding quality (BGE-small).

**Batched ingestion.** Embedding 800+ chunks in a single FastEmbed batch caused ONNX runtime memory exhaustion on machines with limited RAM. Implemented batched ingestion with `BATCH_SIZE=16` — adds ~1 minute to ingestion time but works reliably on 8GB machines and provides progress visibility.

**Strict grounding prompt.** The system prompt explicitly instructs the LLM: *"Answer using ONLY the context below. If the answer isn't there, say so."* This prevents hallucinated facts about IT topics — a non-negotiable behavior for enterprise ITSM use cases.

**Source citations.** Every answer surfaces the Wikipedia URLs of the retrieved chunks, giving users (and reviewers) a way to verify the answer.

---

## 🗂️ Project Structure
itsm-rag-assistant/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── app.py                    # Streamlit UI
└── src/
├── init.py
├── ingest.py             # Wikipedia → ChromaDB pipeline
└── chain.py              # LCEL RAG chain
---

## 🔮 Future Improvements

- Re-ranking retrieved chunks with a cross-encoder for better precision
- Hybrid search (BM25 + dense embeddings)
- Multi-turn conversation memory with query rewriting
- Eval pipeline using Ragas (faithfulness, answer relevance, context precision)
- Swap Wikipedia for actual enterprise ITSM knowledge bases (Confluence, ServiceNow KB)

---

## 📝 What I Learned

- **LangChain ecosystem versioning matters.** `langchain`, `langchain-core`, and `langchain-community` must be installed as a coherent set — mismatched versions break common imports like `RetrievalQA` and `text_splitter`.
- **Modern LCEL is the way.** The legacy `RetrievalQA` chain is being replaced by composable LCEL pipelines that are easier to debug, stream, and observe.
- **ONNX > PyTorch for inference-only workloads.** FastEmbed's ONNX runtime is dramatically lighter than HuggingFace + PyTorch when you only need embeddings, not training.
- **Memory-aware batch sizing.** Production-style systems must batch their embedding calls; loading hundreds of chunks at once exhausts memory on commodity hardware.
- **Wikipedia loader has a subtle gotcha.** The `wikipedia` library's `auto_suggest=True` default can mangle exact-match queries (e.g., turning "ITIL" into "iti"). Disabling auto-suggest with explicit fallbacks fixed our retrieval coverage.

---

## 📄 License

MIT — feel free to use as a learning resource or starting point.

---

Built by **[Swapnil Ritund Mokashi](https://www.linkedin.com/in/swapnil-ritund-abb00723b)**
GenAI Engineer @ Cognizant — Agentic AI · LLMs · ITSM Automation