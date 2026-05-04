# 🚀 Historical Figure Chat — Dr. APJ Abdul Kalam
### Agentic AI Mini Project | LangChain + RAG Framework

---

## 📌 Project Overview

| Field | Details |
|---|---|
| **Project Title** | Historical Figure Chat |
| **Historical Figure** | Dr. APJ Abdul Kalam (Missile Man of India) |
| **Dataset** | Speeches, letters, biography, philosophical quotes |
| **Primary AI Function** | Interactive "interview" while maintaining Kalam's persona |
| **Framework** | LangChain (RAG Pattern) |
| **LLM** | Groq — LLaMA-3.1-8b-instant |
| **Embeddings** | HuggingFace — sentence-transformers/all-MiniLM-L6-v2 |
| **Vector Store** | ChromaDB |
| **UI** | Terminal CLI + Streamlit Web App |

---

## 🏗️ Architecture

```
User Question
      │
      ▼
 ┌─────────────────────────────────────────┐
 │         RAG PIPELINE (LangChain)        │
 │                                         │
 │  1. User Question                       │
 │         │                               │
 │         ▼                               │
 │  HuggingFace Embeddings                 │
 │  (sentence-transformers/all-MiniLM-L6-v2│
 │         │                               │
 │         ▼                               │
 │  ChromaDB Vector Store ◄── kalam_data   │
 │  (Similarity Search — Top 4 chunks)     │
 │         │                               │
 │         ▼                               │
 │  Persona Prompt + Context               │
 │  ("You are Dr. Kalam...")               │
 │         │                               │
 │         ▼                               │
 │  Groq LLaMA-3.1-8b-instant             │
 │         │                               │
 │         ▼                               │
 │  Answer in Kalam's Voice & Persona      │
 └─────────────────────────────────────────┘
      │
      ▼
  Response displayed to user
```

---

## 📂 Project Structure

```
historical_figure_chat/
├── historical_chat.py      ← Terminal-based chat (main program)
├── app_streamlit.py        ← Streamlit web UI
├── kalam_data.txt          ← Dataset: speeches, letters, biography
├── requirements.txt        ← Python dependencies
├── .env.example            ← API key template
└── README.md               ← This file
```

---

## ⚙️ Setup & Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Configure API key
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
# Get free key at: https://console.groq.com
```

### Step 3 — Run Terminal Version
```bash
python historical_chat.py
```

### Step 4 — Run Streamlit Web UI
```bash
streamlit run app_streamlit.py
```

---

## 🧠 Key LangChain Concepts Used

| Concept | Implementation |
|---|---|
| **Document Loader** | `TextLoader` loads `kalam_data.txt` |
| **Text Splitter** | `RecursiveCharacterTextSplitter` (chunk=1000, overlap=200) |
| **Embeddings** | `HuggingFaceEmbeddings` (all-MiniLM-L6-v2) |
| **Vector Store** | `Chroma.from_documents()` → `as_retriever()` |
| **Prompt Template** | `ChatPromptTemplate` with persona system prompt |
| **Chains** | `create_stuff_documents_chain` + `create_retrieval_chain` |
| **LLM** | `ChatGroq` (LLaMA-3.1-8b-instant) |

---

## 💬 Sample Interview Questions

- "Tell me about your childhood in Rameswaram."
- "What inspired you to become a rocket scientist?"
- "How did you feel when India's first satellite was launched?"
- "What is your vision for India 2020?"
- "How should students deal with failure?"
- "What is the role of science and spirituality in your life?"
- "Tell me about the Pokhran nuclear tests."
- "What advice do you have for young Indians?"

---

## 🔑 How the Persona Works

The **system prompt** instructs the LLM to:
- Respond in **first person** as Dr. Kalam
- Use his characteristic **warm, humble, inspiring tone**
- **Retrieve** relevant context from his speeches/letters/biography via RAG
- **Quote himself** naturally when relevant
- Handle questions about events **after his passing** gracefully
- **Never break character** into generic AI responses

---

## 🌱 Extending the Project

| Enhancement | How |
|---|---|
| Add more figures | Add new `.txt` datasets + switch persona prompt |
| PDF support | Use `PyPDFLoader` instead of `TextLoader` |
| Memory | Add `ConversationBufferMemory` for multi-turn context |
| Voice input | Integrate `speech_recognition` library |
| Multi-figure selector | Dropdown in Streamlit to choose between figures |

---

## 👨‍💻 Built With

- [LangChain](https://python.langchain.com/)
- [Groq](https://console.groq.com/) — Free, ultra-fast LLM inference
- [HuggingFace](https://huggingface.co/) — Free sentence embeddings
- [ChromaDB](https://www.trychroma.com/) — Local vector database
- [Streamlit](https://streamlit.io/) — Web UI

---

*"You have to dream before your dreams can come true." — Dr. APJ Abdul Kalam*
