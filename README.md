# RAG Chat Bot

A Streamlit app for asking questions about PDF documents. Upload one or more PDFs, and the app indexes their text in memory so you can chat with an AI assistant about their contents.

## How it works

1. The app extracts text from PDFs in `doc_files/`.
2. It splits the text into overlapping chunks (1,000 characters with 200 characters of overlap).
3. Google Gemini embeddings and an in-memory vector store make relevant passages searchable.
4. A Groq-hosted language model uses the retrieved passages to answer questions.

The document index and conversation state are held in Streamlit session memory; they are rebuilt when the app session starts again.

## Requirements

- Python 3.10 or newer
- A Google Gemini API key for embeddings
- A Groq API key for chat responses

## Setup

Open a terminal in the project directory and create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root with your API keys:

```dotenv
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

The app loads environment variables with `python-dotenv`. `SERPER_API_KEY` is not currently used by the app.

## Run

```bash
streamlit run app.py
```

Open the local URL shown in the terminal. Upload PDF files in the app, wait for processing, then ask questions in the chat box.

## Project structure

```text
.
├── app.py             # Streamlit interface and retrieval/chat logic
├── requirements.txt   # Python dependencies
└── doc_files/         # Local directory used for uploaded PDFs
```

## Notes

- The app accepts PDF uploads and saves them under `doc_files/` before indexing.
- The vector store is in memory, so documents must be processed again in a new session.
- Keep `.env` private and do not commit API keys.
- Only upload documents you are authorized to use.
