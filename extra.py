from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from collections import defaultdict

# Load the FAISS index
FAISS_INDEX_PATH = "faiss_policies_index"
EMBED_MODEL = "all-minilm"
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

faiss_store = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

# Retrieve all documents (use a high k to get everything)
sample_docs = faiss_store.similarity_search("policy", k=10000) 

# Group documents by policy title
policy_chunks = defaultdict(list)
for doc in sample_docs:
    title = doc.metadata.get("title", "Unknown")
    policy_chunks[title].append(doc)

# Print chunk details for each policy
print(f"Total number of policies found: {len(policy_chunks)}\n")
for title, chunks in policy_chunks.items():
    print(f"Policy: {title}")
    print(f"Number of chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i}: {chunk.page_content[:100]}... | Order: {chunk.metadata.get('order', 'N/A')} | Title: {chunk.metadata.get('title', 'N/A')}")
    print("-" * 80)