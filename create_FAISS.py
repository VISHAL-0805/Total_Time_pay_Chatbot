import os
import re
import pymongo
from bson import ObjectId
from typing_extensions import TypedDict

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph  # Correct import

from langchain_core.documents import Document

# -----------------------------
# MongoDB Connection
# -----------------------------
MONGODB_URI = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
DB_NAME = "company_db"
POLICIES_COLLECTION = "policies"
HOLIDAYS_COLLECTION = "holidays"
LEAVES_COLLECTION = "leaves"
MEETINGS_COLLECTION = "meetings"
REQUESTS_COLLECTION = "requests"

client = pymongo.MongoClient(MONGODB_URI)
db = client[DB_NAME]
policies_collection = db[POLICIES_COLLECTION]
holidays_collection = db[HOLIDAYS_COLLECTION]
leaves_collection = db[LEAVES_COLLECTION]
meetings_collection = db[MEETINGS_COLLECTION]
requests_collection = db[REQUESTS_COLLECTION]

# -----------------------------
# Preprocess: clean + split documents
# -----------------------------
def clean_html(raw_html: str) -> str:
    """Remove HTML tags like <p>, <br>, etc."""
    return re.sub(r"<.*?>", "", raw_html).strip()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=len
)

# -----------------------------
# State schema
# -----------------------------
class MyState(TypedDict):
    docs: list[dict]
    chunks: list[Document]
    faiss_index_path: str

# -----------------------------
# Define node functions
# -----------------------------
def load_docs(state: MyState) -> MyState:
    # Load documents from all five collections
    policy_docs = list(policies_collection.find({"Content": {"$exists": True}}))
    holiday_docs = list(holidays_collection.find({"Description": {"$exists": True}}))
    leave_docs = list(leaves_collection.find({"Content": {"$exists": True}}))
    meeting_docs = list(meetings_collection.find({"Content": {"$exists": True}}))
    request_docs = list(requests_collection.find({"Content": {"$exists": True}}))

    docs = (
        [{**doc, "collection_type": "policies"} for doc in policy_docs] +
        [{**doc, "collection_type": "holidays"} for doc in holiday_docs] +
        [{**doc, "collection_type": "leaves"} for doc in leave_docs] +
        [{**doc, "collection_type": "meetings"} for doc in meeting_docs] +
        [{**doc, "collection_type": "requests"} for doc in request_docs]
    )

    if not docs:
        raise ValueError("No documents found in any collection (policies, holidays, leaves, meetings, requests).")

    state["docs"] = docs
    return {"docs": docs}

def preprocess(state: MyState) -> MyState:
    docs = state["docs"]
    all_chunks: list[Document] = []

    for doc in docs:
        collection_type = doc.get("collection_type", "unknown")

        if collection_type == "policies":
            title = doc.get("Title", "Untitled")
            content = doc.get("Content", "")

        elif collection_type == "holidays":
            title = doc.get("Name", "Untitled")
            content = doc.get("Description", "")
            if "From" in doc and "To" in doc:
                from_date = doc["From"].strftime("%B %d, %Y")
                to_date = doc["To"].strftime("%B %d, %Y")
                content += f" Observed from {from_date} to {to_date}."

        elif collection_type in ["leaves", "meetings", "requests"]:
            title = doc.get("Title", "Untitled")  # Define title for leaves, meetings, requests
            content = doc.get("Content", "")

        else:
            continue

        if not content.strip():
            continue

        cleaned_content = clean_html(content)
        chunks = text_splitter.split_text(cleaned_content)

        for idx, chunk in enumerate(chunks):
            all_chunks.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "title": title,
                        "source_id": str(doc["_id"]) + f"_{idx}",
                        "collection_type": collection_type
                    }
                )
            )

    print(f"Prepared {len(all_chunks)} chunks from {len(docs)} documents (policies, holidays, leaves, meetings, requests).")
    return {"chunks": all_chunks}

def embed_and_index(state: MyState) -> MyState:
    chunks = state["chunks"]
    embeddings = OllamaEmbeddings(model="all-minilm")

    faiss_store = FAISS.from_documents(
        chunks,
        embeddings,
        distance_strategy="IP"
    )

    FAISS_INDEX_PATH = "faiss_policies_holidays_leaves_meetings_requests_index"
    faiss_store.save_local(FAISS_INDEX_PATH)

    print(f"✅ FAISS index saved at: {FAISS_INDEX_PATH}")
    return {"faiss_index_path": FAISS_INDEX_PATH}

# -----------------------------
# Build the graph using StateGraph
# -----------------------------
graph = StateGraph(state_schema=MyState)

graph.add_node("load_docs", action=load_docs)
graph.add_node("preprocess", action=preprocess)
graph.add_node("embed_and_index", action=embed_and_index)

graph.add_edge("load_docs", "preprocess")
graph.add_edge("preprocess", "embed_and_index")

graph.set_entry_point("load_docs")
graph.set_finish_point("embed_and_index")

compiled = graph.compile()

# -----------------------------
# Run the pipeline
# -----------------------------
if __name__ == "__main__":
    initial_state: MyState = {
        "docs": [],
        "chunks": [],
        "faiss_index_path": ""
    }
    result_state = compiled.invoke(initial_state)
    print("Final state:", result_state)