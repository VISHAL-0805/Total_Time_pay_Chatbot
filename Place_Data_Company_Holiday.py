from pymongo import MongoClient
from bson import ObjectId
from datetime import datetime

# -----------------------------
# MongoDB Connection
# -----------------------------
MONGODB_URI = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
client = MongoClient(MONGODB_URI)
db = client["company_db"]  # <- Single DB
holidays_col = db["holidays"]

# -----------------------------
# Holiday Dataset
# -----------------------------
holidays = [
    {
        "_id": ObjectId("6729b3dc01427a1b84420764"),
        "CreatedBy": {
            "UserId": ObjectId("670cd4835c2c7d3124134505"),
            "UserName": "System Admin",
            "Date": datetime(2025, 9, 19, 9, 0, 0)
        },
        "Company": {
            "_id": ObjectId("6569c87b8e2e153522853b03"),
            "Name": "Total Time Pay"
        },
        "Branch": {
            "_id": ObjectId("6569c87b8e2e153522853b02"),
            "Name": "Main Branch"
        },
        "Name": "Diwali",
        "Type": 1,
        "From": datetime(2025, 10, 20),
        "To": datetime(2025, 10, 21),
        "Description": "Diwali is a two-day festival holiday celebrated nationwide.",
        "Start": datetime(2025, 10, 20, 0, 0, 0),
        "End": datetime(2025, 10, 21, 23, 59, 59),
        "IsActive": True,
        "IsDeleted": False,
        "UpdatedBy": {
            "UserId": ObjectId("670cd4835c2c7d3124134505"),
            "UserName": "System Admin",
            "Date": datetime(2025, 9, 19, 9, 5, 0)
        }
    },
    {
        "_id": ObjectId("6729b3dc01427a1b84420765"),
        "CreatedBy": {
            "UserId": ObjectId("670cd4835c2c7d3124134505"),
            "UserName": "System Admin",
            "Date": datetime(2025, 9, 19, 9, 0, 0)
        },
        "Company": {
            "_id": ObjectId("6569c87b8e2e153522853b03"),
            "Name": "Total Time Pay"
        },
        "Branch": {
            "_id": ObjectId("6569c87b8e2e153522853b02"),
            "Name": "Main Branch"
        },
        "Name": "Christmas",
        "Type": 1,
        "From": datetime(2025, 12, 25),
        "To": datetime(2025, 12, 25),
        "Description": "Christmas is a one-day public holiday.",
        "Start": datetime(2025, 12, 25, 0, 0, 0),
        "End": datetime(2025, 12, 25, 23, 59, 59),
        "IsActive": True,
        "IsDeleted": False,
        "UpdatedBy": {
            "UserId": ObjectId("670cd4835c2c7d3124134505"),
            "UserName": "System Admin",
            "Date": datetime(2025, 9, 19, 9, 5, 0)
        }
    },
    {
        "_id": ObjectId("6729b3dc01427a1b84420766"),
        "CreatedBy": {
            "UserId": ObjectId("670cd4835c2c7d3124134505"),
            "UserName": "System Admin",
            "Date": datetime(2025, 9, 19, 9, 0, 0)
        },
        "Company": {
            "_id": ObjectId("6569c87b8e2e153522853b03"),
            "Name": "Total Time Pay"
        },
        "Branch": {
            "_id": ObjectId("6569c87b8e2e153522853b02"),
            "Name": "Main Branch"
        },
        "Name": "New Year",
        "Type": 1,
        "From": datetime(2026, 1, 1),
        "To": datetime(2026, 1, 2),
        "Description": "New Year celebrations marked as a two-day public holiday.",
        "Start": datetime(2026, 1, 1, 0, 0, 0),
        "End": datetime(2026, 1, 2, 23, 59, 59),
        "IsActive": True,
        "IsDeleted": False,
        "UpdatedBy": {
            "UserId": ObjectId("670cd4835c2c7d3124134505"),
            "UserName": "System Admin",
            "Date": datetime(2025, 9, 19, 9, 5, 0)
        }
    }
]

# -----------------------------
# Insert into MongoDB
# -----------------------------
try:
    result = holidays_col.insert_many(holidays, ordered=False)
    print(f"✅ Inserted {len(result.inserted_ids)} holiday documents successfully.")
except Exception as e:
    print("⚠️ Error inserting documents:", e)
