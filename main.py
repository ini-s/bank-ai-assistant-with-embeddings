from openai import AzureOpenAI
from dotenv import load_dotenv
import numpy as np
import os
import json

load_dotenv()

data_folder = "data"
embedded_folder = "data-embeddings"
max_retries = 3


def ensure_dirs():
    os.makedirs(data_folder, exist_ok=True)
    os.makedirs(embedded_folder, exist_ok=True)


def get_paths(data_folder, embedded_folder, fname):
    src_path = os.path.join(data_folder, fname)
    emb_path = os.path.join(embedded_folder, fname + ".npy")
    return src_path, emb_path


def read_file(path):
    try:
        with open(path, 'r', encoding="utf-8") as f:
            document_text = f.read()
        return document_text
    except Exception as e:
        print(e)
        return ""


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def embed_files(client):
    for fname in os.listdir(data_folder):
        if not fname.endswith(".txt"):
            continue
        src_path, emb_path = get_paths(data_folder, embedded_folder, fname)

        if os.path.exists(emb_path):
            print(f"Skipping (already embedded): {fname}")
            continue

        text = read_file(src_path).strip()
        if not text:
            print(f"Skipping empty file: {fname}")
            continue

        try:
            resp = np.array(client.embeddings.create(
                input=text, model="text-embedding-3-small").data[0].embedding)
            np.save(emb_path, resp)
            print(f"Embedded: {fname} -> {emb_path}")

        except Exception as e:
            print(e)


def BANK_AI_ASSISTANT():
    ensure_dirs()

    client = AzureOpenAI(
        api_version="2024-12-01-preview",
        azure_endpoint=os.getenv("API_ENDPOINT"),
        api_key=os.getenv("API_KEY"),
    )

    embed_files(client)

    chat_history = []
    history_limit = 4

    docs = {}
    embeddings = {}

    for fname in os.listdir(data_folder):
        if not fname.endswith(".txt"):
            continue

        doc_path, emb_path = get_paths(data_folder, embedded_folder, fname)

        docs[fname] = lambda p = doc_path: read_file(p)
        if os.path.exists(emb_path):
            embeddings[fname] = np.load(emb_path)
        else:
            print(
                f"WARNING: No embedding found for {fname}. Run embed_data_files.py")

    if not embeddings:
        print("No embeddings loaded. Add .txt files to the data folder and run the script.")
        return

    while True:
        question = input("Ask a question: ")
        if question.strip().lower() in ["q", "quit", "exit"]:
            print("👋 Goodbye!")
            exit()

        try:
            q_embed = np.array(client.embeddings.create(
                input=question, model="text-embedding-3-small").data[0].embedding)
        except Exception as e:
            print(f"Could not compute embedding for question: {e}")
            continue

        k = 3
        scores = []

        for name, emb in embeddings.items():
            score = cosine_similarity(q_embed, emb)
            scores.append((name, score))

        scores_sorted = sorted(scores, key=lambda x: x[1], reverse=True)
        topk_matches = scores_sorted[:k]

        print("--- Top relevant documents ---")
        for i, (name, score) in enumerate(topk_matches):
            print(f"[{i+1}] {name} (score={score:.2f})")

        best_doc_name, best_score = scores_sorted[0]
        context = docs[best_doc_name]()
        print(
            f"\nUsing only {best_doc_name} (Score: {best_score}) for final answer.")

        recent = chat_history[-history_limit:]
        history_for_system = json.dumps(recent, ensure_ascii=False)

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system",
                        "content": f"""You are a concise helpful banking assistant.
                            Your response must be brief and clear.
                            This is your conversation history (most recent {len(recent)} turns): {history_for_system}"""},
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
