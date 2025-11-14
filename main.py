
from openai import AzureOpenAI
from dotenv import load_dotenv
import numpy as np
import os
import json

load_dotenv()

data_folder = "data"
max_retries = 3

def load_file(path):
    try:
        with open(path, 'r', encoding="utf-8") as f:
            document_text = f.read()
        return document_text
    except Exception as e:
        print(e)
        return ""


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# def sync_docs_and_embeddings(client, docs, embeddings, data_folder):
#     try:
#         files = [file for file in os.listdir(data_folder) if file.lower().endswith(".txt")]
#     except Exception as e:
#         files = []

#     for trial in range(max_retries):
#         try:
#             res = client.embeddings.create(input=docs[key](), model="text-embedding-3-small")
#             embeddings[key] = np.array(res.data[0].embedding)

def BANK_AI_ASSISTANT():
    client = AzureOpenAI(
        api_version="2024-12-01-preview",
        azure_endpoint=os.getenv("API_ENDPOINT"),
        api_key=os.getenv("API_KEY"),
    )

    chat_history = []
    history_limit = 4

    docs = {
        "bank_policy": lambda: load_file("bank_policy.txt"),
        "loan_policy": lambda: load_file("loan_policy.txt"),
        "faq": lambda: load_file("faq.txt"),
        "alatxplore.txt": lambda: load_file("alatxplore.txt"),
        "sara-faq": lambda: load_file("sara-faq.txt"),
        "sara-loan": lambda: load_file("sara-loan.txt")
    }

    embeddings = {}
    for key, value in docs.items():
        try:
            res = client.embeddings.create(
                input=value(), model="text-embedding-3-small")
            embeddings[key] = np.array(res.data[0].embedding)
        except Exception as e:
            print(e)

    while True:
        question = input("Ask a question: ")
        if question.strip().lower() in ["q", "quit", "exit"]:
            print("👋 Goodbye!")
            exit()

        q_embed = None
        try:
            q_embed = np.array(client.embeddings.create(
                input=question, model="text-embedding-3-small").data[0].embedding)
        except Exception as e:
            print(e)

        if q_embed is None:
            print("Could not compute embedding for question. Try again later.")
            continue

        best_doc = None
        best_score = -1

        for name, emb in embeddings.items():
            score = cosine_similarity(q_embed, emb)
            if score > best_score:
                best_doc = name
                best_score = score

        print(f"Best match: {best_doc} (score={best_score:.2f})")

        if best_doc is None:
            print("No document embeddings available to answer your question.")
            continue

        context = docs[best_doc]()

        recent = chat_history[-history_limit:]
        history_for_system = json.dumps(recent, ensure_ascii=False)

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system",
                        "content": f"You are a helpful banking assistant. This is your conversation history (most recent {len(recent)} turns): {history_for_system}"},
                    {"role": "user", "content": f"Using this document: {context}\nQuestion: {question}"},
                ]
            )

            response = response.choices[0].message.content
            chat_history.append({"role": "user", "content": question})
            chat_history.append({"role": "assistant", "content": response})
            print(response)

        except Exception as e:
            print(e)


if __name__ == '__main__':
    BANK_AI_ASSISTANT()
