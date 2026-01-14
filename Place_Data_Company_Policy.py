import pymongo
from datetime import datetime
from bson import ObjectId
import os

# -----------------------------
# MongoDB Connection
# -----------------------------
MONGODB_URI = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
DB_NAME = "company_db"  # Use the same DB as holidays, leaves, meetings
COLLECTION_NAME = "policies"

# -----------------------------
# Default Metadata
# -----------------------------
CREATED_BY_USER_ID = ObjectId("658ea116155dfd93b4a58d39")
CREATED_BY_USER_NAME = "Tester"
COMPANY_ID = ObjectId("657b0ee9dc12b7ac514f8b0e")
COMPANY_NAME = "Capsitech"
IS_ACTIVE = True

# -----------------------------
# Directory with policy text files
# -----------------------------
POLICY_FILES_DIR = "policies"

if not os.path.exists(POLICY_FILES_DIR):
    print(f"Error: Directory '{POLICY_FILES_DIR}' does not exist. Please create it and add policy text files.")
    exit(1)

# -----------------------------
# Policy List
# -----------------------------
policies_data = [
    {"Title": "Anti-Harassment Policy"},
    {"Title": "Code of Ethics"},
    {"Title": "Conveyance Facility Policy for Employees at Capsitech"},
    {"Title": "Dress Code Policy at Capsitech"},
    {"Title": "General Policy"},
    {"Title": "Intellectual Property and Confidentiality Policy"},
    {"Title": "Leave Policy"},
    {"Title": "Maternity Leave Policy at Capsitech"},
    {"Title": "Policy on Sexual Harassment"},
    {"Title": "Prohibition of Drugs at Capsitech"},
    {"Title": "Relationships in the Workplace Policy at Capsitech"}
]

# -----------------------------
# Connect to MongoDB
# -----------------------------
try:
    client = pymongo.MongoClient(MONGODB_URI)
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]

    inserted_count = 0
    for i, policy in enumerate(policies_data):
        file_path = os.path.join(POLICY_FILES_DIR, f"{policy['Title']}.txt")
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
        except FileNotFoundError:
            print(f"Warning: File '{file_path}' not found. Skipping policy '{policy['Title']}'.")
            continue
        except Exception as e:
            print(f"Error reading file '{file_path}': {e}. Skipping policy '{policy['Title']}'.")
            continue

        document = {
            "CreatedBy": {
                "UserId": CREATED_BY_USER_ID,
                "UserName": CREATED_BY_USER_NAME,
                "Date": datetime.utcnow()
            },
            "UpdatedBy": {
                "UserId": CREATED_BY_USER_ID,
                "UserName": CREATED_BY_USER_NAME,
                "Date": datetime.utcnow()
            },
            "Company": {
                "_id": COMPANY_ID,
                "Name": COMPANY_NAME
            },
            "Title": policy["Title"],
            "Content": content,
            "Order": i,
            "IsActive": IS_ACTIVE,
            "IsDeleted": False
        }

        try:
            result = collection.insert_one(document)
            print(f"✅ Inserted policy '{policy['Title']}' with ID: {result.inserted_id}")
            inserted_count += 1
        except Exception as e:
            print(f"❌ Error inserting policy '{policy['Title']}': {e}")

    print(f"\n✅ Policy insertion complete. Total policies inserted: {inserted_count}")

except Exception as e:
    print(f"❌ Error connecting to MongoDB: {e}")

finally:
    client.close()
