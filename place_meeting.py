from pymongo import MongoClient

# -----------------------------
# MongoDB Connection
# -----------------------------
MONGODB_URI = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
client = MongoClient(MONGODB_URI)
db = client["company_db"]  # database name

# Target meetings collection
meetings_col = db["meetings"]

# -----------------------------
# Insert Meeting Schema
# -----------------------------
meetings_schema = [
    {
        "Title": "Meeting Booking",
        "Content": "Go to the 'Meeting' section, click 'Meeting', enter the purpose of the meeting, provide the date, start time, end time, and location, select the leaders by first choosing the domain and then their names, add attendees by choosing the domain and selecting their names, enter a remark, and finally click 'Add'."
    }
]

insert_many_result4 = meetings_col.insert_many(meetings_schema)
print("Inserted IDs into 'meetings':", insert_many_result4.inserted_ids)
