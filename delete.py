import shutil
import os

FAISS_INDEX_PATH = "faiss_policies_index"

if os.path.exists(FAISS_INDEX_PATH):
    shutil.rmtree(FAISS_INDEX_PATH)   # deletes entire folder
    print("🗑️ FAISS index deleted.")
else:
    print("No FAISS index found.")
