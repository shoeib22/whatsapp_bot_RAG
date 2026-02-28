from fastapi import FastAPI
from pydantic import BaseModel
import requests
import json

from embeddings import embed_texts
from rag import retrieve

app = FastAPI()


class QuestionRequest(BaseModel):
    question: str


# Load knowledge
texts = []

with open("../data/faq.txt", "r") as f:
    buffer = ""
    brace_count = 0

    for line in f:
        brace_count += line.count("{")
        brace_count -= line.count("}")
        buffer += line

        if brace_count == 0 and buffer.strip():
            try:
                data = json.loads(buffer)
                full_text = f"{data.get('title', '')}. {data.get('content', '')}"
                texts.append(full_text)
            except:
                pass
            buffer = ""

embeddings = embed_texts(texts)


@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question

    chunks = retrieve(question, texts, embeddings, k=3)
    context = "\n\n".join(chunks)

    prompt = f"""
You are an FAQ assistant for Qube Technologies and Xerovolt Innovations.

Answer ONLY using the company information below.
If the answer is not found, say:
"Please contact our team for more information."

Company Information:
{context}

Question:
{question}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3:8b",
            "prompt": prompt,
            "stream": False
        }
    )

    return {"answer": response.json()["response"]}