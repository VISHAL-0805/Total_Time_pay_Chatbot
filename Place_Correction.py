from pymongo import MongoClient

# -----------------------------
# MongoDB Connection
# -----------------------------
MONGODB_URI = "mongodb+srv://d96212945_db_user:vvT2mJ3lVGgqLeX6@company-policy.u3w2qho.mongodb.net/?retryWrites=true&w=majority&appName=Company-Policy"
client = MongoClient(MONGODB_URI)
db = client["company_db"]  
# Target requests collection
requests_col = db["requests"]

# -----------------------------
# Insert Requests Schema
# -----------------------------
requests_schema = [
    {
        "Title": "General Request Addition",
        "Content": "To add any Request; do the following steps: 1) Click on Requests on the left pane. 2) There would be various options to add request from: a) Correction b) Missing Card c) Unauthorized Absence d) Document Update e) Bank Details Update 3) Select any request of your choice. 4) Now; click on '+ request_choice' button to start a request. 5) Add all the respective details. 6) Click on Save. Thus, a request is added."
    },
    {
        "Title": "Correction Request",
        "Content": "To add a Correction request => 1) Click on Requests on the left pane. 2) Select Correction option from the top pane. 3) Click on '+ Correction' button. 4) Select Date, Punch Time and write Description regarding your request. 5) Click on Save. Thus; a Correction request is added."
    },
    {
        "Title": "Missing Card Request",
        "Content": "To add a Missing Card request => 1) Click on Requests on the left pane. 2) Select Missing Card option from the top pane. 3) Click on '+ Missing Card' button. 4) Select Date, Punch Time and write Description regarding your request. 5) Click on Save. Thus; a Missing Card request is added."
    },
    {
        "Title": "Unauthorized Absence Request",
        "Content": "To add a Unauthorized Absence => 1) Click on Requests on the left pane. 2) Select Unauthorized Absence from the top pane. 3) Click on '+ Unauthorized Absence' button. 4) Select Date and type Description regarding your request. 5) Click on Save. Thus; a Unauthorized Absence request is added."
    },
    {
        "Title": "Document Update Request",
        "Content": "To add a Document Update request => 1) Click on Requests on the left pane. 2) Select Document Update option from the top pane. 3) Click on '+ Document Update' button. 4) Select Document Type, write Description and Upload relevant document according to your request. 5) Click on Save. Thus; a Document Update request is added."
    },
    {
        "Title": "Bank Details Update Request",
        "Content": "To add a Bank Details Update request => 1) Click on Requests on the left pane. 2) Select Bank Details Update option from the top pane. 3) Click on '+ Bank Details Update' button. 4) Select Bank Type. As soon as you select Bank Type fill various things. 5) Write Account Holder Name, Bank Account No., Confirm Account no., Bank Name, IFSC code, Bank Address. 6) Upload a Bank Passbook Document. 7) Write Description 8) Click on Save. Thus; a Bank Details Update request is added."
    }
]

insert_result = requests_col.insert_many(requests_schema)
print("Inserted IDs into 'requests':", insert_result.inserted_ids)