import os
from datetime import datetime
from pymongo import MongoClient
from bson import ObjectId
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.docstore.document import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_ollama import OllamaLLM
from pymongo.server_api import ServerApi

# -----------------------------
# Configuration
# -----------------------------
ALLOWED_DOMAINS = ["company policy"]
MONGODB_URI = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
DB_NAME = "company_policy"
COLLECTION_NAME = "policies"
INDEX_NAME = "vector_index"

# -----------------------------
# MongoDB client (persistent)
# -----------------------------
client = MongoClient(MONGODB_URI, server_api=ServerApi('1'), serverSelectionTimeoutMS=5000)
collection = client[DB_NAME][COLLECTION_NAME]

# -----------------------------
# Embed documents if not embedded
# -----------------------------
def embed_documents():
    embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    docs_to_embed = list(collection.find({"embedding": {"$exists": False}}))

    for doc in docs_to_embed:
        text = doc.get("Content", "")
        embedding = embeddings_model.embed_query(text)
        collection.update_one({"_id": doc["_id"]}, {"$set": {"embedding": embedding}})

    print(f"✅ Embedded {len(docs_to_embed)} documents in {COLLECTION_NAME}")

# -----------------------------
# Get vector store
# -----------------------------
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=INDEX_NAME,
        relevance_score_fn="cosine"
    )
    return vectorstore

# -----------------------------
# Setup RAG QA Chain
# -----------------------------
def setup_rag_chain(vectorstore):
    llm = OllamaLLM(model="llama3")
    prompt_template = """
    You are a helpful TTP assistant. Use the following context from the database to answer the question accurately.

    Context: {context}

    Question: {question}

    Answer:
    """
    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": PROMPT}
    )
    return chain

# -----------------------------
# Classify user query
# -----------------------------
def classify_intent(query, llm):
    classification_prompt = f"""
    You are an intent classifier for TTP assistant. Classify the user's query into one category:
    - Company Policy
    - Irrelevant (if it does not fit above)

    Provide only the category name.

    Query: {query}
    """
    response = llm.invoke(classification_prompt).strip().lower()
    return response

# -----------------------------
# Chat loop
# -----------------------------
def chat_with_ttp():
    llm = OllamaLLM(model="llama3")
    print(f"Hi! there I am TTP chatbot , How can i help you? (Time: {datetime.now().strftime('%I:%M %p IST on %B %d, %Y')})")

    vectorstore = get_vectorstore()
    chain = setup_rag_chain(vectorstore)

    context_history = []
    while True:
        query = input("You: ")
        if query.lower() == "quit":
            break

        category = classify_intent(query, llm)
        if category != "company policy":
            print("TTP Bot: I can only answer questions about Company Policy.")
            continue

        context_history.append(query)
        context_str = " ".join(context_history[-2:]) if len(context_history) > 1 else query

        # Run chain
        result_dict = chain.invoke({"query": query, "context": context_str})
        response_text = result_dict.get("result", "")

        print(f"TTP Bot: {response_text}")

        # Optional: reset context for certain triggers
        if any(word in response_text.lower() for word in ["approved", "submitted", "scheduled"]):
            context_history = [query]

# -----------------------------
# Run the chatbot
# -----------------------------
if __name__ == "__main__":
    embed_documents()
    chat_with_ttp()
