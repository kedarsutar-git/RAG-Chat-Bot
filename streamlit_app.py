from dotenv import load_dotenv
load_dotenv()

import os
import tempfile
import uuid

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st


### configuration (env vars with existing defaults)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

try:
    RETRIEVAL_K = max(1, int(os.getenv("RETRIEVAL_K", "3")))
except ValueError:
    RETRIEVAL_K = 3


def get_missing_api_keys():
    missing = []
    if not os.getenv("GROQ_API_KEY"):
        missing.append("GROQ_API_KEY")
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        missing.append("GEMINI_API_KEY (or GOOGLE_API_KEY)")
    return missing


### data in st session

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex


def process_document(uploaded_files):
    missing_keys = get_missing_api_keys()
    if missing_keys:
        st.error(f"Missing required API key(s): {', '.join(missing_keys)}")
        return False

    ## load only this user's uploaded documents via an isolated temporary directory
    docs = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, file in enumerate(uploaded_files):
            safe_name = os.path.basename(file.name)
            temp_path = os.path.join(tmp_dir, f"{idx}.pdf")
            try:
                with open(temp_path, "wb") as f:
                    f.write(file.getvalue())

                loader = PyPDFLoader(temp_path)
                loaded_docs = loader.load()
            except Exception as e:
                st.error(f"Could not read '{safe_name}': {e}")
                return False

            for doc in loaded_docs:
                doc.metadata["source"] = safe_name
            docs.extend(loaded_docs)

    if not docs or not any(doc.page_content.strip() for doc in docs):
        st.error("No readable text found in the uploaded PDF(s).")
        return False

    try:
        ## split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = splitter.split_documents(documents=docs)

        ## embeddings and Vector DB
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        vector_db = InMemoryVectorStore.from_documents(
            documents=docs,
            embedding=embeddings
        )

        ## create an agent - tool, llm, prompt
        llm = ChatGroq(model=GROQ_MODEL)

        @tool
        def retrieve_context(query: str):
            """Retrieve documents relevant to a query from the knowledge base."""
            results = vector_db.similarity_search(query=query, k=RETRIEVAL_K)
            chunks = []
            for doc in results:
                source = doc.metadata.get("source", "uploaded.pdf")
                chunks.append(f"[Source: {source}]\n{doc.page_content}")
            return "\n\n".join(chunks)

        system_prompt = """You are a helpful assistant that answers questions using retrieved context. 
            My knowledge base consists of the details from the uploaded document. 
            ALWAYS use the `retrieve_context` tool for questions requiring external knowledge."""

        memory = InMemorySaver()

        agent = create_agent(
            model=llm,
            tools=[retrieve_context],
            system_prompt=system_prompt,
            checkpointer=memory
        )
    except Exception as e:
        st.error(f"Failed to process documents or initialize the chatbot: {e}")
        return False

    st.session_state.agent = agent
    st.session_state.document_uploaded = True
    return True


### missing key notice
missing_keys = get_missing_api_keys()
if missing_keys:
    st.warning(
        f"Missing required API key(s): {', '.join(missing_keys)}. "
        "Set them in your `.env` file or deployment secrets before uploading documents."
    )


### upload ui
if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label="Select PDF Files", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        with st.spinner("Processing..."):
            success = process_document(uploaded)
        if success:
            st.rerun()


## chat ui

if st.session_state.document_uploaded and st.session_state.agent:
    if st.sidebar.button("Upload new PDFs / Reset"):
        st.session_state.document_uploaded = False
        st.session_state.agent = None
        st.session_state.messages = []
        st.session_state.thread_id = uuid.uuid4().hex
        st.rerun()

    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content")
        st.chat_message(role).markdown(content)

    query = st.chat_input("Ask anything related to uploaded documents....")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        st.chat_message("user").markdown(query)

        try:
            response = st.session_state.agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                {"configurable": {"thread_id": st.session_state.thread_id}}
            )
            answer = response["messages"][-1].content
        except Exception as e:
            st.session_state.messages.pop()
            st.error(f"Could not generate a response: {e}")
        else:
            st.chat_message("ai").markdown(answer)
            st.session_state.messages.append({"role": "ai", "content": answer})
