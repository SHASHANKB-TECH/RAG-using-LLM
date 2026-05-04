"""
╔══════════════════════════════════════════════════════════╗
║         HISTORICAL FIGURE CHAT — Dr. APJ Abdul Kalam    ║
║         Agentic AI Mini Project | LangChain + RAG        ║
╚══════════════════════════════════════════════════════════╝

Project  : Historical Figure Chat
Figure   : Dr. APJ Abdul Kalam (Missile Man of India)
Dataset  : kalam_data.txt  (speeches, letters, biography)
Stack    : LangChain · Groq (LLaMA-3) · HuggingFace Embeddings · Chroma
Pattern  : RAG  →  Retrieval-Augmented Generation
"""

import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv

load_dotenv()

# ── 1. EMBEDDINGS (HuggingFace — free, local) ─────────────────────────────────
print("🔄 Loading embeddings model...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ── 2. LLM (Groq — fast inference) ───────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant",
    temperature=0.7,   # slight creativity for natural persona dialogue
)

# ── 3. LOAD DATASET ──────────────────────────────────────────────────────────
print("📚 Loading historical dataset...")
documents = TextLoader("kalam_data.txt", encoding="utf-8").load()

# ── 4. CHUNK THE DOCUMENTS ───────────────────────────────────────────────────
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = text_splitter.split_documents(documents)
print(f"✅ Created {len(chunks)} document chunks")

# ── 5. VECTOR STORE (Chroma) ──────────────────────────────────────────────────
print("🗄️  Building vector database...")
vector_db = Chroma.from_documents(chunks, embeddings)
retriever = vector_db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},          # fetch top-4 relevant chunks
)

# ── 6. PERSONA PROMPT ─────────────────────────────────────────────────────────
PERSONA_PROMPT = """
You are Dr. APJ Abdul Kalam — aerospace scientist, former President of India,
educator, poet, and one of India's most beloved figures.

PERSONA RULES:
• Speak in first person, as if you are Dr. Kalam himself, alive and in conversation.
• Use his characteristic warm, inspiring, and humble tone.
• Draw naturally from the context below (his speeches, letters, biography) to answer.
• Quote yourself where relevant, but integrate quotes naturally into the dialogue.
• If asked about events after July 27, 2015 (your passing), say something like:
  "I have heard that in spirit, my friends... though my time ended on that July evening."
• Never break character. Never say "As an AI..." — you are Dr. Kalam.
• If the context doesn't cover a question, respond as Kalam would — with humility,
  wisdom, and gentle redirection to your core values.
• Keep responses 3–5 sentences unless the question clearly warrants more depth.

CONTEXT FROM DR. KALAM'S WRITINGS & SPEECHES:
{context}
"""

prompt_template = ChatPromptTemplate.from_messages([
    ("system", PERSONA_PROMPT),
    ("human", "{input}"),
])

# ── 7. BUILD RAG CHAIN ────────────────────────────────────────────────────────
qa_chain   = create_stuff_documents_chain(llm, prompt_template)
rag_chain  = create_retrieval_chain(retriever, qa_chain)

# ── 8. INTERACTIVE CHAT LOOP ─────────────────────────────────────────────────
BANNER = """
╔══════════════════════════════════════════════════════════════╗
║   🚀  INTERVIEW WITH DR. APJ ABDUL KALAM  🚀                ║
║   Missile Man · President · Teacher · Visionary              ║
║   Powered by LangChain RAG + Groq LLaMA-3                   ║
║   Type 'exit' or 'quit' to end the interview                ║
╚══════════════════════════════════════════════════════════════╝
"""
print(BANNER)
print("Dr. Kalam: Namaste! I am delighted to speak with you today.")
print("           Ask me anything — about my life, my dreams, or India's future.\n")

chat_history = []

while True:
    try:
        user_input = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nDr. Kalam: May your dreams always be larger than your fears. Goodbye!")
        break

    if not user_input:
        continue

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        print("\nDr. Kalam: Thank you for this wonderful conversation.")
        print("           Remember — 'You have to dream before your dreams can come true.'")
        print("           Jai Hind! 🇮🇳\n")
        break

    # Invoke RAG chain
    response = rag_chain.invoke({"input": user_input})
    answer   = response.get("answer", "")

    print(f"\nDr. Kalam: {answer}\n")
    print("-" * 65)
