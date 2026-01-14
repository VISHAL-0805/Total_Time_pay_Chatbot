from pymongo import MongoClient

# -----------------------------
# MongoDB Connection
# -----------------------------
MONGODB_URI = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
client = MongoClient(MONGODB_URI)
db = client["company_db"]  # <- Single database

old_collection = db["company_data"]

# Target collections in the same DB
policies_col = db["policies"]
holidays_col = db["holidays"]
leaves_col = db["leaves"]
meetings_col = db["meetings"]
requests_col = db["requests"]  # New collection for requests

# -----------------------------
# Split Logic
# -----------------------------
for doc in old_collection.find():
    # ---- Requests ----
    if (
        doc.get("RequestType") in [
            "Correction",
            "Missing Card",
            "Unauthorized Absence",
            "Document Update",
            "Bank Details Update",
        ]
        or "PunchTime" in doc
        or "DocumentType" in doc
        or "BankAccountNo" in doc
        or "Description" in doc
    ):
        requests_col.insert_one(doc)

    # ---- Leave Policies ----
    elif "Leave" in doc.get("Title", "") and "Employee" not in doc:
        policies_col.insert_one(doc)

    # ---- Holidays ----
    elif "Holiday" in doc.get("Name", "") or doc.get("Type") in [1, 2]:
        holidays_col.insert_one(doc)

    # ---- Employee Leaves ----
    elif "EmpId" in doc or "Employee" in doc:
        leaves_col.insert_one(doc)

    # ---- Meetings ----
    elif "Title" in doc and "Date" in doc and "Attendees" in doc:
        meetings_col.insert_one(doc)

    # ---- Fallback: Policy ----
    else:
        policies_col.insert_one(doc)

print("✅ Migration complete. Data split into 5 collections in the same DB.")