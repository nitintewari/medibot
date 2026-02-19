# MediBot 🩺 — RAG Medical Chatbot with spaCy NER

> An AI-powered medical Q&A assistant using Retrieval-Augmented Generation (RAG) enhanced with spaCy Named Entity Recognition for intelligent symptom extraction.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────┐
│   SymptomExtractor      │  ← spaCy NER 
│  • Symptom detection    │
│  • Severity scoring     │
│  • Negation filtering   │
│  • Duration extraction  │
└────────────┬────────────┘
             │ Enriched Query
             ▼
┌─────────────────────────┐
│   FAISS Vector Store    │  ← HuggingFace Embeddings
│   (Medical PDFs)        │
└────────────┬────────────┘
             │ Top-K Chunks
             ▼
┌─────────────────────────┐
│   Mistral-7B (LLM)      │  ← HuggingFace Endpoint
│   Symptom-aware prompt  │
└────────────┬────────────┘
             │
             ▼
       Streamlit UI
```

---

## ✨ Features

### Base (AIwithhassan/medical-chatbot)
- RAG pipeline with LangChain
- FAISS vector store for fast similarity search
- Mistral-7B via HuggingFace for answer generation
- Streamlit conversational interface

### 🆕 Added by Nitin Tewari
| Feature | Description |
|---|---|
| **spaCy NER** | Extracts medical symptoms from free text using PhraseMatcher |
| **Severity Scoring** | Classifies symptoms as High 🔴 / Medium 🟡 / Low 🟢 |
| **Negation Detection** | Filters out negated symptoms ("no fever" → fever excluded) |
| **Duration Extraction** | Captures "for 3 days", "since Monday" from queries |
| **Query Enrichment** | Augments FAISS retrieval query with structured symptom context |
| **Symptom Sidebar** | Real-time sidebar showing detected entities per query |
| **Conversation Memory** | Full chat history preserved across turns |
| **Source Transparency** | Expandable source document panel for each answer |

---

## 🚀 Setup & Installation

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/medical-chatbot.git
cd medical-chatbot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

### 3. Set HuggingFace token
```bash
export HUGGINGFACEHUB_API_TOKEN=your_token_here
```
Get a free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

### 4. Create FAISS vector store (first time only)
```bash
python create_memory_for_llm.py
```

### 5. Run the app
```bash
streamlit run medibot.py
```

---

## 📁 File Structure

```
medical-chatbot/
├── medibot.py                 # Main Streamlit app (enhanced)
├── symptom_extractor.py       # 🆕 spaCy NER module (Nitin Tewari)
├── create_memory_for_llm.py   # PDF → FAISS vector store
├── connect_memory_with_llm.py # LangChain RAG chain setup
├── data/                      # Medical PDF knowledge base
├── vectorstore/db_faiss/      # Pre-built FAISS index
└── requirements.txt
```

---

## 🧪 Example

**User:** `"I have severe headache and high fever for 3 days, no vomiting"`

**spaCy extracts:**
```
Symptoms:  headache (severity: high), fever (severity: high)
Duration:  3 days
Negated:   vomiting  ← excluded from retrieval
```

**Enriched query to FAISS:**
```
"I have severe headache and high fever for 3 days, no vomiting.
 Symptoms identified: headache, fever. Duration: 3 days."
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| NLP / NER | spaCy `en_core_web_md` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS (CPU) |
| LLM | Mistral-7B-Instruct via HuggingFace |
| Framework | LangChain |
| UI | Streamlit |
| Language | Python 3.10+ |

---

## 👤 Author

**Nitin Tewari**
MS Data Science, Indiana University Bloomington
[LinkedIn](https://linkedin.com/in/nitintewari39) · [GitHub](https://github.com/nitintewari39)

---

## 📄 License
MIT — Base repo credit: [AIwithhassan/medical-chatbot](https://github.com/AIwithhassan/medical-chatbot)
