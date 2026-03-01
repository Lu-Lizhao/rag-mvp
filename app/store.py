from dataclasses import dataclass
from typing import List, Dict, Any
import time

@dataclass
class HistoryItem:
    ts: float
    doc_id: str
    question: str
    answer: str
    citations: List[Dict[str, Any]]

HISTORY: List[HistoryItem] = []

def add_history(doc_id, question, answer, citations):
    HISTORY.append(HistoryItem(time.time(), doc_id, question, answer, citations))

def list_history():
    return [
        {
            "time": item.ts,
            "doc_id": item.doc_id,
            "question": item.question,
            "answer": item.answer,
            "citations": item.citations,
        }
        for item in HISTORY
    ]