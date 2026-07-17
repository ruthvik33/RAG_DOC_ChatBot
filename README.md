# Conversational RAG with PDF Uploads & Chat History

A conversational Retrieval-Augmented Generation (RAG) web application built with **Streamlit** and **LangChain**. This application allows users to upload PDF documents, index them, and have context-aware conversations about the document content.

---

## 🚀 Features

- **Multi-PDF Uploads**: Upload multiple PDF documents simultaneously.
- **Document Chunking & Vector Search**: Automatic text extraction, chunking using `RecursiveCharacterTextSplitter`, and vector storage with `Chroma`.
- **Hugging Face Embeddings**: Uses `BAAI/bge-small-en-v1.5` to generate high-quality text embeddings.
- **History-Aware Chat**: Reformulates follow-up questions based on the conversation history to maintain context during the chat.
- **Groq LLM Integration**: Powered by LLMs via Groq (e.g., `openai/gpt-oss-120b` or custom models).
- **Session Management**: Supports multiple sessions using custom Session IDs.

---

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **Orchestration**: [LangChain](https://www.langchain.com/)
- **Vector Store**: [Chroma DB](https://www.trychroma.com/)
- **Embeddings**: [Hugging Face Transformers](https://huggingface.co/)
- **LLM Provider**: [Groq](https://groq.com/)

---

## 📋 Prerequisites

Before running the application, make sure you have:
- Python **3.13+**
- A **Groq API Key**
- A **Hugging Face Token** (if using restricted repositories or model APIs)
- A **LangChain API Key** (optional, for LangSmith tracing and monitoring)

---

## ⚙️ Installation & Setup

### 1. Clone or Navigate to the Project Directory
Ensure you are in the project root directory.

### 2. Configure Environment Variables
Create a `.env` file in the root directory and configure the following variables:

```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_hugging_face_token_here

# Optional: LangSmith Tracing
LANGCHAIN_API_KEY=your_langchain_api_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=RAG-CHATBOT
```

### 3. Install Dependencies

You can install the dependencies using **pip** or **uv** (recommended since `uv.lock` is present).

#### Using `uv` (Recommended)
```bash
uv pip install -r requirements.txt
```
*Or, if using `uv` project features:*
```bash
uv sync
```

#### Using `pip`
```bash
pip install -r requirements.txt
```

---

## 🏃 Running the Application

To start the Streamlit server, run:

```bash
streamlit run app.py
```

Once running, the application will be accessible in your web browser, typically at `http://localhost:8501`.

---

## 💡 How It Works

1. **Document Loading & Chunking**: Uploaded PDFs are parsed page-by-page. The text is split into chunks of `5000` characters with a `500` character overlap to preserve context across chunks.
2. **Vector Embedding**: The chunks are embedded using `BAAI/bge-small-en-v1.5` and stored in a local `Chroma` vector store.
3. **History-Aware Retrieval**: When you ask a question, the application uses your chat history to reformulate the query into a standalone question. It then retrieves the most relevant document chunks from Chroma.
4. **Response Generation**: The retrieved context and question are sent to the Groq LLM to generate a concise, context-based answer.
