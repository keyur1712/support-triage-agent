"""FastAPI webhook. Point Twilio's WhatsApp sandbox (or any chat tool) to POST /whatsapp."""
from xml.sax.saxutils import escape

from fastapi import FastAPI, Form
from fastapi.responses import Response

from agent import handle_message

app = FastAPI(title="Support Triage Agent")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(message: str = Form(...), customer: str = Form("web")):
    r = handle_message(message, customer)
    category = r["intent"].category if r.get("intent") else "unknown"
    return {"reply": r["reply"], "escalated": r["escalated"], "category": category}


@app.post("/whatsapp")
def whatsapp(Body: str = Form(...), From: str = Form("unknown")):
    r = handle_message(Body, From)
    twiml = f"<Response><Message>{escape(r['reply'])}</Message></Response>"
    return Response(content=twiml, media_type="application/xml")
