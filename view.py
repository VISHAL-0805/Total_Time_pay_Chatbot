from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi

uri = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"

client = MongoClient(uri, server_api=ServerApi('1'))

try:
    # Pick the same database/collection you inserted into
    db = client["company_policy"]
    policies = db["policies"]

    # Fetch one document
    one_doc = policies.find_one()
    print("👉 One document:", one_doc)

    # Fetch all documents
    print("\n👉 All documents in 'policies':")
    for doc in policies.find():
        print(doc)

    # Fetch with a filter (example: only "Dress Code Policy")
    print("\n👉 Filtered result:")
    for doc in policies.find({"title": "Dress Code Policy"}):
        print(doc)

except Exception as e:
    print("❌ Error:", e)
