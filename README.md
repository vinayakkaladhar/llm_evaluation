# LLM Evaluation & RAG Testing

A hands-on toolkit for building, testing, and evaluating **Retrieval-Augmented Generation (RAG)** pipelines with LangChain and the [RAGAS](https://docs.ragas.io/) evaluation framework.

---

## What's Inside

| Area | Description |
|------|-------------|
| **RAG pipelines** | Q&A systems backed by Chroma or FAISS vector stores |
| **RAGAS evaluation** | pytest-based tests measuring context precision, recall, faithfulness, response relevancy, factual correctness, and topic adherence |
| **Chat apps** | Streamlit UIs and CLI tools with conversation history |
| **Embedding demos** | OpenAI and Ollama embedding generation and similarity search |

---

## Prerequisites

- Python 3.9+
- An **OpenAI API key** (set as `OPENAI_API_KEY`)
- [Ollama](https://ollama.com/) (optional — only needed for local-model scripts)

---

## Installation

```bash
git clone https://github.com/vinayakkaladhar/llm-evaluation.git
cd llm-evaluation

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install langchain langchain-openai langchain-community langchain-chroma \
            langchain-text-splitters ragas streamlit requests pytest pytest-asyncio \
            faiss-cpu numpy
```

Set your API key:

```bash
export OPENAI_API_KEY="sk-..."
```

---

## Quick Start

### Run a RAG Q&A session

```bash
python rag.py
```

Loads `product-data.txt` into a Chroma vector store and answers your question via GPT-4.

### Vector similarity search

```bash
python vector.py        # Chroma backend
python vectorFaiss.py   # FAISS backend
```

Both search `job_listings.txt` and return the most relevant documents.

### Chat app with memory (Streamlit)

```bash
streamlit run message_history.py
```

Opens a browser-based Agile Guide chatbot that remembers the conversation across turns.

---

## Running the Evaluation Tests

Tests use [RAGAS](https://docs.ragas.io/) metrics to score a live RAG endpoint (`https://rahulshettyacademy.com/rag-llm/ask`).

```bash
pytest                                      # run all tests
pytest test_faithfulness.py -v             # run a single file verbosely
pytest -s                                   # show print output
```

### What each test measures

| File | Metric | Pass threshold |
|------|--------|---------------|
| `test_context_precision.py` | Context Precision (no reference) | — |
| `test_context_recall.py` | Context Recall | — |
| `test_context_recall_parameterized.py` | Context Recall (parameterised from `data.json`) | ≥ 0.5 |
| `test_faithfulness.py` | Faithfulness | > 0.5 |
| `test_response_relevancy.py` | Response Relevancy | ≥ 0.9 |
| `test_multiple_metrics.py` | Response Relevancy + Factual Correctness | — |
| `test_topic_adherence.py` | Topic Adherence (multi-turn, from `multiconversation.json`) | ≥ 0.0 |
| `test_rubric_score.py` | Custom rubric scoring (1–5 scale) | > 6 |
| `test_synthetic_dataset.py` | Synthetic test-set generation from `.docx` files | — |

Tests are **async** (`pytest-asyncio` with `asyncio_mode = auto`). The `channelling` fixture in `conftest.py` provides a shared GPT-4 / LangchainLLMWrapper instance.

---

## Demo Scripts

These files are standalone scripts or Streamlit apps, not pytest tests:

| File | How to run | What it does |
|------|------------|-------------|
| `chat_cli.py` | `python chat_cli.py` | CLI prompt → GPT-4 answer |
| `cuisine_suggester.py` | `streamlit run cuisine_suggester.py` | Cuisine suggester (Ollama Mistral) |
| `speech_generator.py` | `streamlit run speech_generator.py` | Speech generator (title + emotion) |
| `agile_guide_ollama.py` | `streamlit run agile_guide_ollama.py` | Agile guide (Ollama Gemma 2b) |
| `agile_guide_history.py` | `streamlit run agile_guide_history.py` | Agile guide with message history (OpenAI) |
| `agile_coach_cli.py` | `python agile_coach_cli.py` | CLI Agile coach with conversation memory |
| `embedding_demo.py` | `python embedding_demo.py` | OpenAI embedding generation demo |
| `embedding_similarity.py` | `python embedding_similarity.py` | Embedding similarity calculator (Ollama) |

---

## Project Structure

```
llm_evaluation/
├── rag.py                  # LangChain RAG pipeline (Chroma + OpenAI)
├── vector.py               # Chroma similarity search
├── vectorFaiss.py          # FAISS similarity search
├── message_history.py      # Streamlit chat app with history
├── utils.py                # JSON file reader utility
│
├── conftest.py             # Shared pytest fixture (GPT-4 + RAGAS wrapper)
├── pytest.ini              # Asyncio configuration
│
├── test_context_precision.py       # RAGAS evaluation tests
├── test_context_recall.py
├── test_context_recall_parameterized.py
├── test_faithfulness.py
├── test_response_relevancy.py
├── test_multiple_metrics.py
├── test_topic_adherence.py
├── test_rubric_score.py
├── test_synthetic_dataset.py
│
├── chat_cli.py                     # Demo scripts and Streamlit apps
├── cuisine_suggester.py
├── speech_generator.py
├── agile_guide_ollama.py
├── agile_guide_history.py
├── agile_coach_cli.py
├── embedding_demo.py
└── embedding_similarity.py
│
├── data.json               # Parameterised test fixtures (single-turn)
├── multiconversation.json  # Multi-turn conversation fixture
├── product-data.txt        # Knowledge base for RAG pipeline
└── job_listings.txt        # Knowledge base for vector search
```

---

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `langchain` / `langchain-openai` | LLM chains, prompts, OpenAI integration |
| `langchain-chroma` | Chroma vector store |
| `faiss-cpu` | FAISS vector index |
| `ragas` | RAG evaluation metrics |
| `streamlit` | Web UI for chat apps |
| `pytest` + `pytest-asyncio` | Async test runner |

---

## Notes

- OpenAI API keys **must not** be hard-coded in source files — use environment variables.
- Ollama-based scripts require the relevant model to be pulled first, e.g. `ollama pull mistral`.
- `test_synthetic_dataset.py` expects `.docx` files in the working directory for synthetic dataset generation.
