import os, csv, time
from twilio.rest import Client
from dotenv import load_dotenv

load_dotenv()
client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
BASE_URL = os.getenv("BASE_URL")

with open("numbers.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        call = client.calls.create(
            to=row["phone"],
            from_=os.getenv("TWILIO_NUMBER"),
            url=f"{BASE_URL}/voice",
            status_callback=f"{BASE_URL}/status",
            status_callback_event=["completed", "no-answer", "busy", "failed"],
        )
        print(f"Calling {row['name']} ({row['phone']}) -> {call.sid}")
        time.sleep(30)  # one call at a time for the demo