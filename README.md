# PDF RAG Chatbot

A Streamlit app that lets you upload PDF files and ask questions about their contents. It splits each user's PDFs into text chunks, creates Gemini embeddings, and uses a LangChain agent with Groq to retrieve relevant passages and answer questions.

## Features

- Upload one or more PDF files in the browser
- Per-session document isolation (uploaded PDFs are processed in a temporary directory and automatically deleted right after loading)
- Retrieve relevant document passages (with source filenames) for each question
- Chat with an agent powered by Groq
- Keep each conversation isolated in Streamlit session state with a unique `thread_id`
- Reset the session and upload new PDFs from the sidebar
- Friendly error handling for missing API keys, unreadable/empty PDFs, and API errors

## Requirements

- Python 3.10 or newer
- A Google AI API key for Gemini embeddings (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
- A Groq API key for chat completions (`GROQ_API_KEY`)

## Setup

1. Clone this repository and enter its directory.
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   On Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS or Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root with your API keys:

   ```dotenv
   GROQ_API_KEY=your_groq_api_key
   GEMINI_API_KEY=your_google_ai_api_key
   ```

   `langchain-google-genai` checks `GOOGLE_API_KEY` first and falls back to `GEMINI_API_KEY`, so either variable works.

   Optional overrides:

   ```dotenv
   EMBEDDING_MODEL=gemini-embedding-2
   GROQ_MODEL=openai/gpt-oss-120b
   RETRIEVAL_K=3
   ```

5. Start the app:

   ```bash
   streamlit run streamlit_app.py
   ```

Streamlit prints a local URL to open in your browser. Upload PDFs in the app, then ask questions about them. Use **Upload new PDFs / Reset** in the sidebar to start over with different documents.

## Deployment notes

- Do not commit `.env` (it is ignored by Git). On hosting platforms such as Streamlit Community Cloud, add `GROQ_API_KEY` and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in the app's secrets/environment variables.
- Uploaded PDFs are never stored in a shared folder on disk; each upload is read from an isolated `tempfile.TemporaryDirectory()` and removed immediately after parsing.
- The vector store and conversation memory live in per-session RAM, so refreshing the page or restarting the server clears them, and very large PDFs or many concurrent users can increase memory usage.
- By default `RETRIEVAL_K=3`, so broad questions like summarizing an entire long PDF may miss context; increase `RETRIEVAL_K` if needed.

## Project files

```text
.
├── requirements.txt    # Pinned Python dependencies
└── streamlit_app.py    # Streamlit application
```

## Current model configuration

By default, the app uses `gemini-embedding-2` for embeddings and `openai/gpt-oss-120b` through Groq for chat. You can override these using the `EMBEDDING_MODEL` and `GROQ_MODEL` environment variables.

