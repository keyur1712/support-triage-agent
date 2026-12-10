"""
Customer Support Triage Agent (LangGraph)

Flow:
  classify -> (lead) capture_lead
           -> (complaint / urgent) escalate
           -> retrieve -> (low similarity) escalate
                       -> draft -> review -> (ok) finalize / (not ok) escalate
"""
import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

MODEL = os.getenv("MODEL_NAME", "claude-sonnet-5-5")
llm = ChatAnthropic(model=MODEL, temperature=0, max_tokens=800)

BASE = Path(__file__).parent
FAQ = json.loads((BASE / "data" / "faq.json").read_text(encoding="utf-8"))
SIM_THRESHOLD = 0.15

# ---------- simple retrieval (TF-IDF, no embedding cost) ----------
_docs = [f"{f['q']} {f['a']}" for f in FAQ]
_vec = TfidfVectorizer(stop_words="english").fit(_docs)
_matrix = _vec.transform(_docs)


def search_faq(query: str, k: int = 2):
    scores = cosine_similarity(_vec.transform([query]), _matrix)[0]
    ranked = sorted(range(len(FAQ)), key=lambda i: scores[i], reverse=True)[:k]
    return [(FAQ[i], float(scores[i])) for i in ranked]


# ---------- structured outputs ----------
class Intent(BaseModel):
    category: Literal["faq", "order_status", "complaint", "lead", "other"]
    urgency: Literal["low", "medium", "high"]
    summary: str = Field(description="One-line summary of the customer's message")


class Review(BaseModel):
    grounded: bool = Field(description="True only if every claim in the reply is supported by the context")
    polite: bool
    reason: str


# ---------- state ----------
class State(TypedDict, total=False):
    message: str
    customer: str
    intent: Intent
    context: list
    top_score: float
    draft: str
    review: Review
    reply: str
    escalated: bool


# ---------- nodes ----------
def classify(state: State) -> State:
    out = llm.with_structured_output(Intent).invoke(
        "Classify this customer message for a small online business.\n"
        f"Message: {state['message']}"
    )
    return {"intent": out}


def retrieve(state: State) -> State:
    hits = search_faq(state["message"])
    return {"context": [h[0] for h in hits], "top_score": hits[0][1]}


def draft(state: State) -> State:
    ctx = "\n".join(f"Q: {c['q']}\nA: {c['a']}" for c in state["context"])
    msg = llm.invoke(
        "You are a friendly support agent. Answer ONLY using the context below. "
        "Keep it under 80 words. If the context does not answer, say a human will follow up.\n\n"
        f"Context:\n{ctx}\n\nCustomer: {state['message']}"
    )
    return {"draft": msg.content}


def review(state: State) -> State:
    ctx = json.dumps(state["context"])
    out = llm.with_structured_output(Review).invoke(
        "Review this support reply for safety.\n"
        f"Context: {ctx}\nReply: {state['draft']}\n"
        "Is every factual claim supported by the context, and is the tone polite?"
    )
    return {"review": out}


def finalize(state: State) -> State:
    return {"reply": state["draft"], "escalated": False}


def escalate(state: State) -> State:
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "customer": state.get("customer", "unknown"),
        "message": state["message"],
        "intent": state["intent"].model_dump() if state.get("intent") else None,
    }
    with open(BASE / "escalations.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "reply": "Thanks for reaching out. I have passed this to our team and a human will get back to you shortly.",
        "escalated": True,
    }


def capture_lead(state: State) -> State:
    path = BASE / "leads.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "customer", "message", "summary"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), state.get("customer", "unknown"),
                    state["message"], state["intent"].summary])
    return {"reply": "Thanks for your interest! Our sales team will contact you soon.", "escalated": False}


# ---------- routing ----------
def route_after_classify(state: State) -> str:
    i = state["intent"]
    if i.category == "lead":
        return "capture_lead"
    if i.category == "complaint" or i.urgency == "high":
        return "escalate"
    return "retrieve"


def route_after_retrieve(state: State) -> str:
    return "draft" if state["top_score"] >= SIM_THRESHOLD else "escalate"


def route_after_review(state: State) -> str:
    r = state["review"]
    return "finalize" if (r.grounded and r.polite) else "escalate"


def build_graph():
    g = StateGraph(State)
    for name, fn in [("classify", classify), ("retrieve", retrieve), ("draft", draft),
                     ("review", review), ("finalize", finalize), ("escalate", escalate),
                     ("capture_lead", capture_lead)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route_after_classify,
                            ["capture_lead", "escalate", "retrieve"])
    g.add_conditional_edges("retrieve", route_after_retrieve, ["draft", "escalate"])
    g.add_edge("draft", "review")
    g.add_conditional_edges("review", route_after_review, ["finalize", "escalate"])
    for end_node in ("finalize", "escalate", "capture_lead"):
        g.add_edge(end_node, END)
    return g.compile()


graph = build_graph()


def handle_message(message: str, customer: Optional[str] = None) -> dict:
    return graph.invoke({"message": message, "customer": customer or "unknown"})
