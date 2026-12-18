import os, json, datetime, requests
from flask import Flask, request, Response
from twilio.twiml.voice_response import VoiceResponse, Gather
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)
BASE_URL = os.getenv("BASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("MODEL_ID", "gemini-2.5-flash-lite").replace("gemini/", "")
KNOWLEDGE = open("knowledge.txt", encoding="utf-8").read()
os.makedirs("logs", exist_ok=True)

SYSTEM_PROMPT = f"""You are a polite phone assistant for Technosoft Engineering Projects Limited.
Answer ONLY using the company information below. Keep every answer to 1-2 short spoken sentences.
If the caller asks something not covered below (pricing, quotes, jobs, contracts, technical specifics),
or asks to talk to a person, reply with exactly the single word: ESCALATE

COMPANY INFORMATION:
{KNOWLEDGE}"""

INTRO = ("Hello, this is the virtual assistant from Technosoft Engineering Projects Limited. "
         "We are a global engineering and digital solutions company, established in 1999, "
         "offering product engineering, plant layout design, industrial automation, and AI solutions. "
         "Do you have any questions about our services?")

calls = {}  # CallSid -> {"history": [...], "escalate": False, "log": [...]}


def log(call_sid, speaker, text):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {speaker}: {text}"
    print(line)
    with open(f"logs/{call_sid}.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    calls[call_sid]["log"].append({"time": ts, "speaker": speaker, "text": text})


def ask_llm(history):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    # Gemini uses the role "model" instead of "assistant"
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user",
         "parts": [{"text": m["content"]}]}
        for m in history
    ]
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 150},
    }
    r = requests.post(
        url,
        headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
        json=body,
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def say(resp, text):
    resp.say(text, voice="Polly.Aditi", language="en-IN")


def listen(resp, prompt_text):
    g = Gather(input="speech", action=f"{BASE_URL}/respond", method="POST",
               language="en-IN", speech_timeout="auto", timeout=6)
    say(g, prompt_text)
    resp.append(g)
    say(resp, "I didn't hear anything. Thank you for your time. Goodbye!")
    resp.hangup()


@app.route("/voice", methods=["POST"])
def voice():
    sid = request.form["CallSid"]
    calls[sid] = {"history": [], "escalate": False, "log": [],
                  "to": request.form.get("To", "")}
    resp = VoiceResponse()
    log(sid, "AGENT", INTRO)
    listen(resp, INTRO)
    return Response(str(resp), mimetype="text/xml")


@app.route("/respond", methods=["POST"])
def respond():
    sid = request.form["CallSid"]
    if sid not in calls:
        calls[sid] = {"history": [], "escalate": False, "log": [], "to": ""}
    user_text = request.form.get("SpeechResult", "").strip()
    resp = VoiceResponse()

    if not user_text:
        listen(resp, "Sorry, I could not hear you. Could you please repeat?")
        return Response(str(resp), mimetype="text/xml")

    log(sid, "CUSTOMER", user_text)
    lower = user_text.lower()

    if any(w in lower for w in ["not interested", "bye", "goodbye", "no thanks", "no thank you"]):
        msg = "Thank you for your time. Have a great day. Goodbye!"
        log(sid, "AGENT", msg)
        say(resp, msg)
        resp.hangup()
        return Response(str(resp), mimetype="text/xml")

    calls[sid]["history"].append({"role": "user", "content": user_text})
    try:
        answer = ask_llm(calls[sid]["history"])
    except Exception as e:
        print("LLM error:", e)
        answer = "ESCALATE"

    if "ESCALATE" in answer.upper():
        calls[sid]["escalate"] = True
        msg = "Thank you for your question. Our executive will connect with you shortly. Goodbye!"
        log(sid, "AGENT", msg + "  [FLAGGED: executive follow-up needed]")
        say(resp, msg)
        resp.hangup()
        return Response(str(resp), mimetype="text/xml")

    calls[sid]["history"].append({"role": "assistant", "content": answer})
    log(sid, "AGENT", answer)
    listen(resp, answer + " Anything else I can help you with?")
    return Response(str(resp), mimetype="text/xml")


@app.route("/status", methods=["POST"])
def status():
    sid = request.form["CallSid"]
    st = request.form["CallStatus"]
    if st in ("completed", "no-answer", "busy", "failed", "canceled"):
        data = calls.get(sid, {"log": [], "escalate": False})
        summary = {
            "call_sid": sid, "to": request.form.get("To"), "status": st,
            "duration_sec": request.form.get("CallDuration"),
            "needs_executive_followup": data.get("escalate", False),
            "conversation": data.get("log", []),
        }
        with open(f"logs/{sid}.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        with open("logs/summary.csv", "a", encoding="utf-8") as f:
            f.write(f"{sid},{summary['to']},{st},{summary['duration_sec']},{summary['needs_executive_followup']}\n")
    return ("", 204)


if __name__ == "__main__":
    app.run(port=5000)