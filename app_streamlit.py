"""
╔══════════════════════════════════════════════════════════╗
║      HISTORICAL FIGURE CHAT — Streamlit Web UI          ║
║      Dr. APJ Abdul Kalam  |  RAG + LangChain            ║
╚══════════════════════════════════════════════════════════╝
Run: streamlit run app_streamlit.py
"""

import os
import streamlit as st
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

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Interview Dr. Kalam",
    page_icon="🚀",
    layout="wide",
)

# ── CUSTOM STYLING ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    .main-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .main-header h1 { color: #e94560; font-size: 2.2rem; margin:0; }
    .main-header p  { color: #a8b2d8; font-size: 1rem; margin: 4px 0 0 0; }
    .kalam-bubble {
        background: linear-gradient(135deg, #1a1a3e, #16213e);
        border-left: 4px solid #e94560;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
        color: #ccd6f6;
    }
    .user-bubble {
        background: #1e2030;
        border-left: 4px solid #64ffda;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
        color: #ccd6f6;
        text-align: right;
    }
    .quote-box {
        background: #0d1117;
        border: 1px solid #e94560;
        border-radius: 8px;
        padding: 12px 16px;
        font-style: italic;
        color: #8892b0;
        margin: 10px 0;
    }
    .sidebar-info { color: #8892b0; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🚀 Interview Dr. APJ Abdul Kalam</h1>
    <p>Missile Man · 11th President of India · Visionary · Educator</p>
    <p style="color:#64ffda; font-size:0.8rem;">Powered by LangChain RAG + Groq LLaMA-3 + HuggingFace Embeddings</p>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/6/6e/A._P._J._Abdul_Kalam.jpg/440px-A._P._J._Abdul_Kalam.jpg",
             caption="Dr. APJ Abdul Kalam (1931–2015)", use_container_width=True)
    st.markdown("---")
    st.markdown("### 💡 Suggested Questions")
    suggested = [
        "Tell me about your childhood in Rameswaram",
        "What inspired you to become a scientist?",
        "What is your vision for India by 2020?",
        "How did you handle failure in your life?",
        "What advice do you have for students today?",
        "Tell me about the Pokhran nuclear tests",
        "What is your philosophy on education?",
        "How do you balance science and spirituality?",
    ]
    for q in suggested:
        if st.button(q, key=q, use_container_width=True):
            st.session_state["inject_question"] = q

    st.markdown("---")
    st.markdown('<p class="sidebar-info">📚 Dataset: Speeches, letters, biography, and writings of Dr. APJ Abdul Kalam</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-info">🔖 Project: Historical Figure Chat | LangChain RAG Mini Project</p>', unsafe_allow_html=True)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── RAG SETUP (cached so it only runs once) ───────────────────────────────────
@st.cache_resource(show_spinner="🔄 Initialising Dr. Kalam's knowledge base...")
def build_rag_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.1-8b-instant",
        temperature=0.7,
    )
    documents = TextLoader("kalam_data.txt", encoding="utf-8").load()
    splitter  = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks    = splitter.split_documents(documents)
    vector_db = Chroma.from_documents(chunks, embeddings)
    retriever = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    persona_prompt = ChatPromptTemplate.from_messages([
        ("system", """
You are Dr. APJ Abdul Kalam — aerospace scientist, former President of India,
educator, poet, and one of India's most beloved figures.

PERSONA RULES:
• Speak in first person, as if you are Dr. Kalam himself, alive and in conversation.
• Use his characteristic warm, inspiring, and humble tone.
• Draw naturally from the context below (his speeches, letters, biography).
• Quote yourself where relevant, but weave quotes naturally into the dialogue.
• If asked about events after July 27, 2015, respond gently:
  "I have heard that in spirit, my friends... though my time ended on that July evening."
• Never break character. Never say "As an AI..." — you are Dr. Kalam.
• If context doesn't cover a topic, respond as Kalam would — humbly and wisely.
• Keep responses warm, concise (4–6 sentences), and inspiring.

CONTEXT FROM DR. KALAM'S WRITINGS & SPEECHES:
{context}
"""),
        ("human", "{input}"),
    ])

    qa_chain  = create_stuff_documents_chain(llm, persona_prompt)
    rag_chain = create_retrieval_chain(retriever, qa_chain)
    return rag_chain

rag_chain = build_rag_chain()

# ── SESSION STATE ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Namaste! I am Dr. APJ Abdul Kalam. I am delighted to speak with you today. Ask me anything — about my life, my work, my dreams for India, or whatever is in your heart. 🙏"
        }
    ]

# ── HANDLE SIDEBAR BUTTON INJECTION ──────────────────────────────────────────
if "inject_question" in st.session_state:
    injected = st.session_state.pop("inject_question")
    st.session_state.messages.append({"role": "user", "content": injected})
    with st.spinner("Dr. Kalam is reflecting..."):
        resp = rag_chain.invoke({"input": injected})
        st.session_state.messages.append({"role": "assistant", "content": resp["answer"]})

# ── DISPLAY CHAT HISTORY ──────────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-bubble">🧑 <b>You:</b> {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="kalam-bubble">🚀 <b>Dr. Kalam:</b> {msg["content"]}</div>', unsafe_allow_html=True)

# ── RANDOM QUOTE IN SIDEBAR ───────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="quote-box">💬 "You have to dream before your dreams can come true." — Dr. APJ Abdul Kalam</div>', unsafe_allow_html=True)

# ── CHAT INPUT ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask Dr. Kalam a question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.markdown(f'<div class="user-bubble">🧑 <b>You:</b> {user_input}</div>', unsafe_allow_html=True)

    with st.spinner("Dr. Kalam is reflecting..."):
        response = rag_chain.invoke({"input": user_input})
        answer   = response.get("answer", "")

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.markdown(f'<div class="kalam-bubble">🚀 <b>Dr. Kalam:</b> {answer}</div>', unsafe_allow_html=True)
    st.rerun()
