import os
import re
import time 
import numpy as np
import streamlit as st
from typing import List, TypedDict
from sklearn.metrics.pairwise import cosine_similarity
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.prompts import PromptTemplate
from langsmith import Client                       
from langsmith import traceable                            

# -----------------
# FAISS Index Path
# -----------------
FAISS_INDEX_PATH = "faiss_policies_holidays_leaves_meetings_requests_index"

# ------------------------
# Load Embeddings and LLM
# ------------------------
embeddings = OllamaEmbeddings(model="all-minilm")

# ✅ Set decoding parameters
llm = OllamaLLM(
    model="llama3.2:3b",
    temperature=0.1,
    top_p=0.85,
    top_k=0,
    stream=True
)

# -----------------
# Load FAISS Index
# -----------------
if not os.path.exists(FAISS_INDEX_PATH):
    raise ValueError(f"FAISS index not found at {FAISS_INDEX_PATH}. Please run the indexing script first.")

faiss_store = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings=embeddings,
    allow_dangerous_deserialization=True,
)

# -------------------
# RAG Prompt Template
# -------------------
rag_template = """
You are an AI HR assistant for the company. 
Your job is to answer ONLY from the given context (Company Policies, Holidays, Leaves, Meetings, Requests). 
If the answer is not in the context, say the fallback message exactly.

---

Conversation Summary:
{summary}

Recent Conversation:
{history}

Retrieved Company Documents:
{context}

---

User Question: {query}

---

Answering Rules:
1. Answer only from the provided context. Never invent information.
2. Be concise, professional, and clear.
3. Do not include source references or citations in the response.
4. If multiple sources give conflicting information, summarize both and clarify the difference without mentioning source numbers or titles.
5. If the context does not contain the answer, respond with exactly:
   "Sorry, I can only answer queries related to Company Policies, Holidays, Leaves, and Meetings."

---

Final Answer:
"""

prompt = PromptTemplate(
    input_variables=["context", "query", "history", "summary"], 
    template=rag_template
)

# ✅ Use new LangChain pipeline style 
llm_chain = prompt | llm

# -----------------
# LangSmith Setup
# -----------------
# Initialize LangSmith client
langsmith_client = Client()  # Assumes environment variables are set

# Wrap LLM chain invocation with traceable decorator
@traceable(run_type="chain", project_name=os.getenv("LANGCHAIN_PROJECT", "TTP_Chatbot"))
def traced_llm_chain_invoke(inputs):
    return llm_chain.invoke(inputs)

# -------------
# State schema
# -------------
class ChatState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    response: str
    history: List[dict]
    summary: str
    response_time: float  # Added to track response time

# -----------------
# Helper utilities
# -----------------
def format_context(docs: List[Document]) -> str:
    parts: List[str] = []
    for i, doc in enumerate(docs, start=1):
        title = doc.metadata.get("title") or doc.metadata.get("Title") or f"Source {i}"
        parts.append(f"[Source {i} - {title}]\n{doc.page_content}")
    return "\n\n".join(parts)

def format_history(history: List[dict]) -> str:
    return "\n".join([f"Q: {h['query']}\nA: {h['response']}" for h in history[-5:]])

def extract_text_from_chain_output(raw_result) -> str:
    if raw_result is None:
        return "Sorry, I can only answer queries related to Company Policies, Holidays, Leaves, and Meetings."
    if isinstance(raw_result, str):
        return raw_result
    if isinstance(raw_result, dict):
        for key in ("content", "text", "response"):
            if key in raw_result and isinstance(raw_result[key], str):
                return raw_result[key]
        if "choices" in raw_result:
            try:
                return raw_result["choices"][0]["message"]["content"]
            except Exception:
                pass
    if hasattr(raw_result, "content"):
        return getattr(raw_result, "content")
    return str(raw_result)

def is_ambiguous_query(query: str) -> bool:
    ambiguous_words = r"\b(it|this|that|those|them|how many|what is)\b"
    return bool(re.search(ambiguous_words, query.lower()))

# ------------------------------
# Generalized query augmentation
# ------------------------------
semantic_embedder = OllamaEmbeddings(model="all-minilm")

def embed_text(text: str):
    try:
        return semantic_embedder.embed_query(text)
    except Exception:
        return np.zeros(384)

def normalize_query(query: str) -> str:
    """Normalize query by lowercasing, removing extra spaces, and standardizing terms."""
    query = query.lower().strip()
    query = re.sub(r'\s+', ' ', query)
    query = re.sub(r'\b(leaves)\b', 'leave', query)
    return query

def augment_query_with_history(query: str, history: List[dict]) -> str:
    """Augment query with context from history based on semantic similarity."""
    normalized_query = normalize_query(query)
    if not history:
        return normalized_query

    query_vec = embed_text(normalized_query)
    best_match = None
    best_score = -1
    best_docs = []
    
    for h in history[-5:]:
        hist_query = normalize_query(h.get('query', ''))
        combined_text = f"{hist_query} {h.get('response', '')}"
        combined_vec = embed_text(combined_text)
        score = cosine_similarity([query_vec], [combined_vec])[0][0]
        if score > best_score and score > 0.7:
            best_score = score
            best_match = hist_query
            best_docs = h.get('docs', [])

    if best_match:
        return f"{normalized_query} (related to previous query: {best_match})"
    return normalized_query

# -----------------------
# Conversation summarizer
# -----------------------
def update_summary(history: List[dict], prev_summary: str) -> str:
    """Summarize history every 5 turns to keep context light."""
    if len(history) % 5 == 0:  
        convo_text = format_history(history)
        try:
            summary_prompt = f"Summarize this conversation briefly:\n\n{prev_summary}\n{convo_text}"
            summary = llm.invoke(summary_prompt)
            return extract_text_from_chain_output(summary)
        except Exception:
            return prev_summary
    return prev_summary

# ---------------
# Node functions
# ---------------
def retrieve_docs(state: ChatState) -> ChatState:
    query = state["query"]
    history = state["history"]
    augmented_query = augment_query_with_history(query, history)
    results = faiss_store.max_marginal_relevance_search(augmented_query, k=5, fetch_k=15)
    
    query_vec = embed_text(normalize_query(query))
    for h in history[-5:]:
        hist_query = normalize_query(h.get('query', ''))
        hist_vec = embed_text(hist_query)
        if cosine_similarity([query_vec], [hist_vec])[0][0] > 0.7:
            results.extend(h.get('docs', [])[:3]) 
            break
    
    seen_content = set()
    unique_results = []
    for doc in results:
        if doc.page_content not in seen_content:
            seen_content.add(doc.page_content)
            unique_results.append(doc)
    
    return {
        "query": query,
        "retrieved_docs": unique_results[:5], 
        "response": state.get("response", "") or "",
        "history": history,
        "summary": state.get("summary", ""),
        "response_time": state.get("response_time", 0.0)  # Initialize response_time
    }

def generate_response(state: ChatState) -> ChatState:
    query = state["query"]
    docs = state.get("retrieved_docs") or []
    history = state["history"]
    summary = update_summary(history, state.get("summary", ""))

    if not docs:
        return {
            "query": query,
            "retrieved_docs": [],
            "response": "Sorry, I can only answer queries related to Company Policies, Holidays, Leaves, and Meetings.",
            "history": history,
            "summary": summary,
            "response_time": 0.0
        }

    context = format_context(docs)
    history_text = format_history(history)

    try:
        # Measure response time manually (optional, since LangSmith will track it)
        start_time = time.time()
        raw_response = traced_llm_chain_invoke({
            "context": context,
            "query": query,
            "history": history_text,
            "summary": summary
        })
        response_time = time.time() - start_time
        response_text = extract_text_from_chain_output(raw_response)
        response_text = re.sub(r'$$   Source \d+   $$|$$   Source \d+.*?   $$|$$   Source \d+ - .*?   $$', '', response_text).strip()
    except Exception:
        response_text = "Sorry, I can only answer queries related to Company Policies, Holidays, Leaves, and Meetings."
        response_time = 0.0

    # 🔹 Post-processing: Validate response consistency
    query_vec = embed_text(normalize_query(query))
    for h in history[-5:]:
        hist_query = normalize_query(h.get('query', ''))
        hist_vec = embed_text(hist_query)
        if cosine_similarity([query_vec], [hist_vec])[0][0] > 0.7:
            prev_response = h.get('response', '')
            resp_vec = embed_text(response_text)
            prev_resp_vec = embed_text(prev_response)
            if cosine_similarity([resp_vec], [prev_resp_vec])[0][0] < 0.5:
                response_text = prev_response
                response_time = h.get('response_time', 0.0)
                break

    # 🔹 Validate relevance
    resp_vec = embed_text(response_text)
    doc_vecs = [embed_text(doc.page_content) for doc in docs]
    sim_scores = [cosine_similarity([resp_vec], [dv])[0][0] for dv in doc_vecs]
    if max(sim_scores, default=0) < 0.4:
        response_text = "Sorry, I can only answer queries related to Company Policies, Holidays, Leaves, and Meetings."
        response_time = 0.0

    return {
        "query": query,
        "retrieved_docs": docs,
        "response": response_text,
        "history": history,
        "summary": summary,
        "response_time": response_time
    }

# ---------------------------
# Streamlit ChatGPT-style UI
# ---------------------------
st.set_page_config(page_title="TTP Chatbot", layout="wide")
st.markdown(
    """
    <style>
    .user-bubble {
        background-color:#DCF8C6;
        color:black;
        padding:10px;
        border-radius:15px;
        max-width:80%;
        text-align:left;
        margin-left:auto;
        margin-bottom:5px;
    }
    .bot-bubble {
        background-color:#ECECEC;
        color:black;
        padding:10px;
        border-radius:15px;
        max-width:80%;
        text-align:left;
        margin-right:auto;
        margin-bottom:5px;
    }
    .chat-container {
        display:flex;
        flex-direction:column;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("TTP Chatbot 🤖")
st.write("Ask me about Company Policies, Holidays, Leaves, and Meetings.")

if "history" not in st.session_state:
    st.session_state.history = []
if "summary" not in st.session_state:
    st.session_state.summary = ""

# Chat container
chat_container = st.container()

def render_chat(show_sources=False):
    chat_container.empty()
    with chat_container:
        for i, msg in enumerate(st.session_state.history):
            st.markdown(f"<div class='user-bubble'>You: {msg['query']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='bot-bubble'>Bot: {msg['response']}</div>", unsafe_allow_html=True)
            st.write(f"Response Time: {msg.get('response_time', 0.0):.2f} seconds")  # Display response time
            if show_sources and msg.get("docs"):
                with st.expander(f"View Sources for Q{i+1}"):
                    for doc in msg["docs"]:
                        st.write(f"Source: {doc.metadata.get('title','Unknown')}")
                        st.write(doc.page_content[:300] + "...")

# Input
user_input = st.text_input("Type your message and press Enter:")

if user_input.strip():
    with st.spinner("Generating response..."):
        initial_state: ChatState = {
            "query": user_input,
            "retrieved_docs": [],
            "response": "",
            "history": st.session_state.history,
            "summary": st.session_state.summary,
            "response_time": 0.0
        }
        retrieved_state = retrieve_docs(initial_state)
        result_state = generate_response(retrieved_state)
        response = result_state.get("response", "")
        st.session_state.history.append({
            "query": user_input, 
            "response": response,
            "docs": result_state.get("retrieved_docs", []),
            "response_time": result_state.get("response_time", 0.0)  # Store response time
        })
        st.session_state.summary = result_state["summary"]

# Render chat with toggle for sources
show_sources = st.checkbox("Show Sources")
render_chat(show_sources=show_sources)

# Add Reset button
if st.button("Reset Chat"):
    st.session_state.history = []
    st.session_state.summary = ""
    st.rerun()