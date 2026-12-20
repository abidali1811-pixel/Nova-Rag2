# NovaTech Policy Assistant — RAG Chatbot

## Resume-ready project description

Built a Streamlit-based retrieval-augmented generation (RAG) chatbot that answers questions about company policies from uploaded PDF documents. Implemented PDF text extraction and cleaning, configurable text chunking, semantic embeddings with Sentence Transformers, and vector storage and similarity search with Pinecone. Integrated Groq's OpenAI-compatible API to generate concise answers from retrieved document context, with API keys loaded from environment variables.

## Resume bullets

- Developed an interactive Streamlit chat app that lets users upload policy PDFs or use sample content and ask questions in natural language.
- Implemented a RAG pipeline covering PDF extraction, text normalization, configurable chunking, embedding generation, Pinecone indexing, and top-k semantic retrieval.
- Integrated the `all-MiniLM-L6-v2` Sentence Transformers model and Groq chat completions to generate context-grounded answers.
- Added configurable chunk size, overlap, retrieval count, and Pinecone index settings; loaded credentials from a local `.env` file.

## Tech stack

Python · Streamlit · Retrieval-Augmented Generation (RAG) · Pinecone · Sentence Transformers · Groq API · OpenAI Python SDK · PyPDF · LangChain Text Splitters
