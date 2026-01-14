from __future__ import print_function
import os.path
from typing import Dict
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from email.mime.text import MIMEText
import base64

# If modifying scopes, delete token.json
SCOPES = ["https://www.googleapis.com/auth/gmail.send"]

def collect_user_info(state: Dict):
    print("\n Cab Service Request/Cancellation Details:")
    state["name"] = input("Enter your name: ")
    state["email"] = input("Enter your email ID: ")
    state["date"] = input("Enter cab date (YYYY-MM-DD): ")
    state["pickup_location"] = input("Enter pickup location: ")

    while True:
        action = input("Do you want to request or cancel a cab? ").strip().lower()
        if action in ["request", "cancel"]:
            state["action"] = action
            break
        else:
            print("Please type 'request' or 'cancel'.")

    return state

def generate_email_body(state: Dict):
    action_text = "request" if state["action"] == "request" else "cancel"
    state["email_body"] = (
        f"Hello HR,\n\n"
        f"I would like to {action_text} a cab service.\n\n"
        f"Details:\n"
        f"Name: {state['name']}\n"
        f"Email: {state['email']}\n"
        f"Date: {state['date']}\n"
        f"Pickup Location: {state['pickup_location']}\n\n"
        f"Thank you.\n"
    )
    return state

def gmail_authenticate():
    """Authenticate with Gmail API using device login / OAuth"""
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)

    # If no valid creds, start login flow
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                "credentials.json", SCOPES
            )
            creds = flow.run_local_server(port=0)  
        with open("token.json", "w") as token:
            token.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)

def send_email(state: Dict):
    service = gmail_authenticate()

    hr_email = "iamsayantandey007@gmail.com"

    # Create email
    msg = MIMEText(state["email_body"])
    msg["to"] = hr_email
    msg["from"] = state["email"]
    msg["subject"] = f"Cab Service {state['action'].capitalize()}"

    raw_message = base64.urlsafe_b64encode(msg.as_bytes()).decode()

    try:
        message = (
            service.users()
            .messages()
            .send(userId="me", body={"raw": raw_message})
            .execute()
        )
        print(f"Email sent successfully! Message ID: {message['id']}")
    except Exception as e:
        print("Failed to send email:", e)


if __name__ == "__main__":
    state = {}
    state = collect_user_info(state)
    state = generate_email_body(state)
    send_email(state)
