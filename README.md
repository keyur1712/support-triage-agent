# Customer Support Triage Agent (LangGraph)

A stateful multi-step agent that classifies customer messages, answers FAQs from a knowledge base,
captures sales leads, and escalates risky or unanswerable cases to a human.

## Architecture
classify -> route (lead / complaint / faq) -> retrieve (TF-IDF) -> draft -> self-review -> finalize or escalate

Key ideas: LangGraph StateGraph, conditional edges, structured outputs (Pydantic), grounded answers
(self-review guardrail), human escalation log, WhatsApp-ready webhook.

## Run
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your ANTHROPIC_API_KEY
python main.py              # CLI demo
uvicorn app:app --reload    # API: POST /chat, POST /whatsapp
```

## Try these
- "What time do you open?"  -> answered from FAQ
- "I want bulk pricing for 200 units" -> saved to leads.csv
- "My order arrived broken and I am very angry" -> escalated (escalations.jsonl)

## Ideas to extend
Swap TF-IDF for embeddings + a vector DB, add LangGraph `interrupt` for live human approval,
connect the webhook to n8n or Twilio WhatsApp.
