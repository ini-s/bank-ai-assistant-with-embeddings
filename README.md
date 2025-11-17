## 🚀 AI Banking Assistant

### 📝 Overview

This Python script is a command-line chat assistant built on the **Azure OpenAI Service**. It acts as a **Retrieval Augmented Generation (RAG)** system that answers queries by finding the **single most relevant document** from a local knowledge base.

The assistant's primary goal is to provide accurate, concise, and banking-related answers strictly based on the provided local data.

-----

### ✨ Key Features

* **Vectorized Knowledge Base:** Files (`faq.txt`, `bank_policy.txt`, etc.) are converted into **vector embeddings** and persistently stored (`data-embeddings` folder) for efficient semantic search.
* **Semantic Retrieval:** Uses **cosine similarity** between the user's question embedding and the document embeddings to find the absolute **best-match document** instantly.
* **Single-Source RAG:** The LLM's final answer generation is grounded in the text of the single most relevant document found via retrieval, ensuring focused and accurate responses.
* **Enhanced System Prompt:** Explicitly instructs the LLM to be **concise** and to reject non-banking-related queries.
* **Customer Care Fallback:** Directs users to customer care if the specific banking-related answer is not found in the best retrieved context.

-----

### ⚙️ Prerequisites

* **Python:** Python 3.x must be installed.
* **Dependencies:** The required Python libraries are `openai`, `python-dotenv`, and **`numpy`** (`scikit-learn` is not strictly needed for this version, but `numpy` is crucial for vector math).
* **Azure OpenAI Service:** You need an active Azure OpenAI Service instance, including an **API Key**, **Endpoint**, and deployed models for both **Chat** (e.g., `gpt-4o-mini`) and **Embeddings** (e.g., `text-embedding-3-small`).

-----

### ▶️ How to Run

1.  **Preparation:** Ensure your policy files (`.txt` files) are placed in the `data` folder.
2.  **Start the Assistant:** Run the main Python script from your terminal.
    * *Note:* The first run will create and save the necessary embeddings in the `data-embeddings` folder.
3.  **Ask a Question:** Enter your banking-related query at the prompt.
4.  **Exit:** Type **`q`** (or `quit`/`exit`) to end the session.
