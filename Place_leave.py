from pymongo import MongoClient

# -----------------------------
# MongoDB Connection
# -----------------------------
MONGODB_URI = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
client = MongoClient(MONGODB_URI)
db = client["company_db"]  # database name

# Target leaves collection
leaves_col = db["leaves"]

# -----------------------------
# Insert Leave Schema
# -----------------------------
leaves_schema = [
    {
        "Title": "Leave Request",
        "Content": "Go to the 'Leaves' section, click on 'Leave', select the leave type, choose a date for a single-day leave or tick for multiple days, then if single day select 'Full Day' or 'Half Day', provide a reason, upload a document if required, and finally click 'Add Leave Request'."
    }
]

insert_result = leaves_col.insert_many(leaves_schema)
print("Inserted IDs into 'leaves':", insert_result.inserted_ids)
