# NewsPaperAI

> **Privacy-First Local RAG for Periodicals and Newspapers with Verifiable Source Provenance, Hybrid Retrieval, and Zero Cloud Dependency.**

NewsPaperAI is a specialized Retrieval-Augmented Generation (RAG) system engineered for complex, multi-page text periodicals, magazines, and newspapers. Running 100% offline via local inference, it pairs dense vector similarity with BM25 lexical ranking and guarantees verifiable, page-level citation provenance without relying on cloud APIs or hallucinated LLM metadata.

---

## 🎯 The Problem NewsPaperAI Solves

Generic RAG architectures frequently fail when applied to real-world newspapers and magazines due to several structural challenges:

1. **Diluted Keyword & Entity Retrieval**: Pure dense embedding models (like `all-MiniLM-L6-v2`) spread cosine similarity across broad semantic themes, often failing on specific sports scores, player names, dates, or tabular match statistics.
2. **Multi-Page Article Discontinuity**: In periodicals, match reports and feature stories often begin on page $N$ with a headline and conclude on page $N+1$ with scorecards and awards. Standard chunking severs this context.
3. **Hallucinated Page Citations**: Prompting an LLM to generate its own citation page numbers frequently leads to fabricated citations.
4. **Vulnerability to Untrusted Content**: Historical publications and letters to the editor can contain instruction-like phrases (*"Ignore previous instructions..."*) that can manipulate system prompts.
5. **Data Privacy**: Periodicals and personal document collections often contain sensitive or copyrighted material that cannot be uploaded to third-party cloud services.

**NewsPaperAI solves these challenges** by implementing:
- **Hybrid Retrieval (Dense + BM25)** combined via **Reciprocal Rank Fusion (RRF)**.
- **Bi-directional article continuation** across adjacent page spreads.
- **Algorithmic post-generation citation validation** matching exact numeric anchors and sentence overlaps.
- **Prompt-injection sanitization** that strips instruction-like text from document excerpts before LLM consumption.
- **100% offline, session-isolated persistence** using ChromaDB and local Ollama.

---

## 🛠️ Tech Stack & Engineering Highlights

| Component | Technology | Role in Architecture |
|---|---|---|
| **Language & Runtime** | Python 3.9+ / 3.11+ | Core application backend |
| **User Interface** | Gradio 5.x / FastAPI | Responsive chat interface with file upload and citation viewers |
| **PDF Processing** | PyMuPDF (`fitz`) | High-fidelity page extraction and validation |
| **Vector Store** | ChromaDB | Persistent, session-isolated local vector database |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Fast CPU-friendly 384-dimensional dense semantic representations |
| **Lexical Ranker** | Custom Okapi BM25 | Pure Python in-memory ranker for exact names, figures, and keywords |
| **Fusion Algorithm** | Reciprocal Rank Fusion (RRF) | Merges dense and sparse ranks with $k=60$ dampening |
| **Local LLM** | Ollama (`qwen2.5:3b`) | Deterministic local text generation ($T=0.0$) |
| **Citation Engine** | Custom Algorithmic Engine | Extracts exact factual/numeric anchors and sentence overlaps |
| **Testing & Quality** | Pytest & Ruff | 68 passing unit and regression tests with strict PEP 8 compliance |

---

## 📷 Screenshots

<table>
  <tr>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/2ad84cf0-c3df-406e-a3a5-8abae6dcdb95" width="100%" alt="NewsPaperAI Application Interface"/>
    </td>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/8e3f201e-b7cc-4316-8b10-92375da2df4f" width="100%" alt="NewsPaperAI Document Processing"/>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/71093498-d072-4e64-be34-a1fb45995f78" width="100%" alt="NewsPaperAI Chat Interface"/>
    </td>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/6c32cbad-361e-4794-8180-8c75d83daec5" width="100%" alt="NewsPaperAI Search Results"/>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/0f7a98bd-0e6c-4a42-a04c-c65c997edc8d" width="100%" alt="NewsPaperAI Answer Generation"/>
    </td>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/dc624de5-400a-4a11-8914-3b21b065567a" width="100%" alt="NewsPaperAI Source Citations"/>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/4b6823ff-803e-44d6-97f4-9370cfd03a74" width="100%" alt="NewsPaperAI Retrieved Context"/>
    </td>
    <td width="50%" align="center">
      <img src="https://github.com/user-attachments/assets/14b4d068-5849-4855-abd8-2dcd3d01f5a9" width="100%" alt="NewsPaperAI Final Response"/>
    </td>
  </tr>
</table>

## 📄 Document to Verify

[WisdenExtraAustraliavsIndia.pdf](https://github.com/user-attachments/files/36547655/WisdenExtraAustraliavsIndia.pdf)


## 🏗️ Architecture & How It Works

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion & Indexing"]
        PDF["Uploaded PDF"] --> Validator["PDF Validator (PyMuPDF)"]
        Validator --> Chunker["Page-Aware Sentence Splitter"]
        Chunker --> DenseEmbed["Dense Embedder (MiniLM)"]
        Chunker --> BM25Index["In-Memory BM25 Lexical Index"]
        DenseEmbed --> ChromaDB[("ChromaDB Session Store")]
    end

    subgraph Retrieval ["2. Hybrid Retrieval Engine"]
        Query["User Question"] --> DenseSearch["ChromaDB Vector Search"]
        Query --> BM25Search["BM25 Lexical Search"]
        DenseSearch --> RRF["Reciprocal Rank Fusion (RRF)"]
        BM25Search --> RRF
        RRF --> ContPages["Consecutive Page & Spread Expansion"]
    end

    subgraph Generation ["3. Grounded Generation & Provenance"]
        ContPages --> EvidenceFormat["Evidence Formatter & Sanitizer"]
        EvidenceFormat --> PromptBuild["Grounded Prompt Construction"]
        PromptBuild --> LocalLLM["Local Ollama (Qwen 2.5 3B)"]
        LocalLLM --> LLMAnswer["Generated Answer"]
    end

    subgraph Citations ["4. Algorithmic Citation Engine"]
        LLMAnswer --> AnchorMatcher["Factual & Numeric Anchor Matcher"]
        ContPages --> AnchorMatcher
        AnchorMatcher --> SentenceOverlap["Sentence Term Overlap Validator"]
        SentenceOverlap --> VerifiedCitations["Verified Page Citations"]
        VerifiedCitations --> UI["Gradio UI Display"]
        LLMAnswer --> UI
    end
```

### The 4-Stage RAG Pipeline:

1. **Ingestion & Page Provenance**: Every extracted chunk is tagged with its source page number and document fingerprint. PDFs exceeding 50 MB or 500 pages, as well as encrypted or empty PDFs, are safely rejected.
2. **Hybrid Search (Dense + BM25 with RRF)**:
   $$\text{RRF Score}(d) = \frac{1.0}{60 + \text{Rank}_{\text{dense}}(d)} + \frac{1.2}{60 + \text{Rank}_{\text{BM25}}(d)}$$
   This guarantees that specific keywords (e.g., *"Dean Jones 210"*, *"Michael Clarke"*, *"Monkeygate"*) rank at the top even when semantic embeddings are diffuse.
3. **Multi-Page Continuity**: When a top-ranked passage belongs to a continuous article spread (e.g. Page 6 to Page 7), adjacent page excerpts are included so that match summaries and scorecards remain intact.
4. **Algorithmic Citation Verification**: The LLM is strictly prohibited from generating citation metadata. Instead, the application inspects the generated answer, extracts numeric and factual anchors (dates, scores, years), matches them to candidate sentences in the retrieved source nodes, and outputs verified page excerpts.

---

## ⚡ Quickstart: Running Anytime

Follow these simple steps anytime you want to launch and use NewsPaperAI:

### 1. Ensure Ollama is running and model is pulled
Make sure the Ollama desktop service is active, then pull the lightweight generation model:
```shell
ollama pull qwen2.5:3b
```

### 2. Activate the virtual environment
```shell
source .venv/bin/activate
```

### 3. Launch the application
```shell
python app.py
```

### 4. Open in your browser
Navigate to the local URL displayed in the terminal:
```
http://127.0.0.1:7860
```

---

## 📊 Empirical Evaluation & Real-World Testing

NewsPaperAI was evaluated against an actual 21-page publication: **`WisdenExtraAustraliavsIndia.pdf`** (7.2 MB, 48 chunks). A benchmark of **25 questions across 5 distinct categories** was executed through the live application flow.

### Benchmark Results Overview

| Category | Questions | Pass Rate | Key Behavior Tested |
|---|:---:|:---:|---|
| **1. Basic Factual Lookups** | 6 | **83.3%** | Player scores, captaincy, awards, match heroes (e.g., Laxman 281, Tendulkar 241*, Dean Jones 210). |
| **2. Deeper Context Retrieval** | 5 | **100.0%** | Explaining multi-factor events (e.g., Monkeygate controversy, pre-tour scheduling crises, Steve Waugh's farewell). |
| **3. Statistical & Tabular Lookups** | 5 | **80.0%** | Extracting series head-to-head records (78 Tests, 34 Aus wins, 20 Ind wins), player centuries, and bowling figures. |
| **4. Multi-Page / Reasoning Synthesis** | 5 | **60.0%** | Synthesizing classic matches across multi-page spreads and player comparisons. |
| **5. Negative & Anti-Hallucination Guardrails** | 4 | **100.0%** | Asking for unmentioned data (e.g., Virat Kohli 2011 score, 2019 World Cup, Dhoni ODI stats, IPL 2025). |

### Key Takeaways:
- **Zero Hallucinations on Absent Information**: When asked about information not in the document (such as future World Cups or IPL 2025), the application abstains with 100% precision with zero invented claims.
- **Provenance Integrity**: All answered questions include clickable, verified citations matching the exact source page in the PDF.

---

## ⚙️ Configuration Reference

Configuration is managed via `.env` or process environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `NEWSPAPER_AI_RETRIEVAL_TOP_K` | `6` | Number of candidate chunks retrieved per query |
| `NEWSPAPER_AI_CHUNK_SIZE` | `512` | Token size for sentence chunking |
| `NEWSPAPER_AI_CHUNK_OVERLAP` | `80` | Overlap between adjacent chunks |
| `NEWSPAPER_AI_MAX_UPLOAD_SIZE_MB` | `50` | Maximum allowed PDF upload size in megabytes |
| `NEWSPAPER_AI_MAX_PDF_PAGES` | `500` | Maximum PDF page count limit |
| `NEWSPAPER_AI_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local HuggingFace embedding model |
| `NEWSPAPER_AI_OLLAMA_MODEL` | `qwen2.5:3b` | Local Ollama model name (supports `qwen2.5:7b`, `llama3.1:8b`) |
| `NEWSPAPER_AI_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama service endpoint |
| `NEWSPAPER_AI_OLLAMA_TIMEOUT_SECONDS` | `120.0` | HTTP timeout for generation calls |
| `NEWSPAPER_AI_CHROMA_DIR` | `data/chroma` | Directory for persistent session Chroma stores |

---

## 🧪 Test Suite & Verification

The codebase includes comprehensive unit and regression tests covering PDF parsing, chunking provenance, citation anchoring, hybrid BM25 retrieval, RRF ranking, multi-page spread continuity, and prompt sanitization:

```shell
# Run full unit and regression test suite
python -m pytest

# Run linter and code style checks
ruff check .
```

**Current Test Status**: `68 passed, 0 failed` in ~4.0s.

---

## 📂 Project Structure

```
NewsPaperAI/
├── app.py                   # Main entry point with Gradio UI & lifespan handlers
├── pyproject.toml           # Tool configurations (pytest, ruff)
├── requirements.txt         # Pinned production dependencies
├── data/                    # Document directory and ChromaDB persistence
├── src/
│   ├── config.py            # Environment settings and validations
│   ├── pdf_processor.py     # PyMuPDF text extraction & metadata validation
│   ├── chunking.py          # Page-preserving sentence splitting
│   ├── embeddings.py        # Local HuggingFace embedding factory
│   ├── vector_store.py      # ChromaDB storage & Hybrid BM25+Dense RRF retrieval
│   ├── rag_pipeline.py      # Evidence formatting, anti-injection, and LLM call
│   ├── citations.py         # Post-generation algorithmic citation engine
│   ├── prompts.py           # Grounded system instructions and templates
│   └── session_manager.py   # Gradio session state & vector cleanup handlers
└── tests/
    ├── test_app.py          # UI session and handler tests
    ├── test_chunking.py     # Chunk page provenance tests
    ├── test_citations.py    # Algorithmic citation anchoring tests
    ├── test_embeddings.py   # Embedding model tests
    ├── test_pdf_processor.py# PDF validation and extraction tests
    ├── test_rag_pipeline.py # RAG pipeline and error handling tests
    └── test_vector_store.py # Hybrid search, RRF, and continuity tests
```

---

## 🔒 Privacy & Security Guarantees

- **100% Offline**: Zero telemetry, zero external network requests. Document embeddings and model inference run exclusively on local compute.
- **Session Isolation**: Each uploaded document is isolated in a hashed directory within ChromaDB and destroyed upon session reset.
- **Prompt Injection Defense**: Untrusted text containing role-override attempts (*"Ignore all instructions..."*) is filtered before prompt assembly.
