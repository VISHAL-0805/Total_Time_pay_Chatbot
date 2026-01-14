from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi

uri = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
client = MongoClient(uri, server_api=ServerApi('1'))

db = client["company_policy"]


db["policies"].delete_many({})
print("✅ All documents deleted from 'policies'.")