import hashlib
import os
import re
import unicodedata
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()


SAMPLE = """NovaTech Systems: Company Policies and FAQs.
Warranty Policy. All NovaTech laptops come with a 1-year limited hardware warranty from the date of purchase. The battery is covered for 6 months only. The warranty does not cover accidental damage, liquid spills or physical damage such as a cracked screen.
NovaCare+ Accident Shield costs Rs. 3,499 per year and covers one accidental damage or liquid spill claim per year, with a Rs. 1,500 deductible.
Return and Replacement Policy. Customers can request a return or replacement within 7 days of delivery if the product is dead on arrival, has a major defect, or was delivered damaged. Personal preferences such as design or colour are not valid reasons for a return.
Refund Policy. Refunds are credited to the original payment method within 7 to 10 business days after inspection.
Shipping. Standard delivery takes 3 to 7 business days. Free shipping on orders above Rs. 50,000. NovaTech does not ship outside India.
Service centers. The Pune service center is open Monday to Friday, 10 AM to 6 PM, and is closed on weekends. The Mumbai center is open all 7 days.
Payments. Cash on Delivery is available only for orders below Rs. 1,00,000."""

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "RAHg")
DEFAULT_INDEX_NAME = "rahg-rag"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
UNKNOWN_ANSWER = "I don't know; the document doesn't provide that information."
RULES = (
    f"You are {DEFAULT_ASSISTANT_NAME}, a helpful assistant for the uploaded document. "
    "Answer only using the supplied context. If the answer is not in the context, "
    f"say exactly: {UNKNOWN_ANSWER} Keep it short and friendly."
)


@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBEDDING_MODEL)


def extract_pdf_text(pdf_bytes):
    reader = PdfReader(BytesIO(pdf_bytes))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not text.strip():
        raise ValueError("No readable text was found in the PDF.")
    return text


def clean_and_chunk(raw_text, chunk_size, chunk_overlap):
    clean_text = unicodedata.normalize("NFKC", raw_text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        raise ValueError("The document is empty after text extraction.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(clean_text)


def get_index(api_key, index_name, dimension):
    pinecone = Pinecone(api_key=api_key)
    if not pinecone.has_index(index_name):
        pinecone.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pinecone.Index(index_name)


def ingest_document(api_key, index_name, source, document_bytes, chunks, embedder):
    vectors = embedder.encode(chunks, normalize_embeddings=True)
    index = get_index(api_key, index_name, int(vectors.shape[1]))
    namespace = "doc-" + hashlib.sha256(document_bytes).hexdigest()[:24]
    records = [
        (
            f"chunk-{number}",
            vector.tolist(),
            {"text": chunk, "source": source},
        )
        for number, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]
    index.upsert(vectors=records, namespace=namespace)
    return index, namespace


def answer_question(question, index, namespace, embedder, groq_api_key, model, top_k):
    query_vector = embedder.encode(question, normalize_embeddings=True).tolist()
    result = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace,
    )
    context = "\n\n".join(
        match.metadata.get("text", "")
        for match in result.matches
        if match.metadata and match.metadata.get("text")
    )
    if not context:
        return UNKNOWN_ANSWER

    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=groq_api_key,
    )
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": RULES},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Groq returned an empty answer.")
    return content


st.set_page_config(page_title=f"{DEFAULT_ASSISTANT_NAME} RAG System", page_icon="💬")
st.title(f"{DEFAULT_ASSISTANT_NAME} RAG System")
st.caption("Ask questions about any uploaded PDF or use the built-in sample document.")

with st.sidebar:
    st.header("Setup")
    st.caption("API keys are read from the project's .env file.")
    index_name = st.text_input("Pinecone index name", value=DEFAULT_INDEX_NAME)
    groq_model = st.text_input("Groq model", value=DEFAULT_GROQ_MODEL)
    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    use_sample = st.checkbox(
        "Use the built-in sample if no PDF is uploaded",
        value=True,
    )
    chunk_size = st.slider("Chunk size", min_value=200, max_value=1500, value=500)
    chunk_overlap = st.slider(
        "Chunk overlap",
        min_value=0,
        max_value=min(400, chunk_size - 1),
        value=min(100, chunk_size - 1),
    )
    top_k = st.slider("Retrieved chunks per answer", min_value=1, max_value=6, value=3)
    build_clicked = st.button("Build knowledge base", type="primary")

if build_clicked:
    pinecone_api_key = os.getenv("PINECONE_API_KEY", "")
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    if not pinecone_api_key or not groq_api_key:
        st.error("Add PINECONE_API_KEY and GROQ_API_KEY to the .env file first.")
    elif not index_name.strip():
        st.error("Enter a Pinecone index name.")
    elif uploaded_pdf is None and not use_sample:
        st.error("Upload a PDF or enable the built-in sample.")
    else:
        if uploaded_pdf is not None:
            document_bytes = uploaded_pdf.getvalue()
            source = uploaded_pdf.name
        else:
            document_bytes = SAMPLE.encode("utf-8")
            source = "built-in NovaTech sample"

        try:
            with st.spinner("Reading, embedding, and indexing the document..."):
                raw_text = (
                    extract_pdf_text(document_bytes)
                    if uploaded_pdf is not None
                    else SAMPLE
                )
                chunks = clean_and_chunk(raw_text, chunk_size, chunk_overlap)
                embedder = load_embedder()
                index, namespace = ingest_document(
                    pinecone_api_key,
                    index_name.strip(),
                    source,
                    document_bytes,
                    chunks,
                    embedder,
                )
            st.session_state["rag"] = {
                "index": index,
                "namespace": namespace,
                "source": source,
            }
            st.session_state["messages"] = []
            st.success(f"Indexed {len(chunks)} chunks from {source}.")
        except Exception as exc:
            st.error(f"Could not build the knowledge base: {exc}")

rag = st.session_state.get("rag")
if rag:
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    st.caption(f"Knowledge base: {rag['source']}")
    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask about the document...")
    if question:
        st.session_state.setdefault("messages", []).append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                if not groq_api_key:
                    raise ValueError("GROQ_API_KEY is missing from the .env file.")
                with st.spinner("Searching the document..."):
                    response = answer_question(
                        question,
                        rag["index"],
                        rag["namespace"],
                        load_embedder(),
                        groq_api_key,
                        groq_model,
                        top_k,
                    )
                st.markdown(response)
                st.session_state["messages"].append(
                    {"role": "assistant", "content": response}
                )
            except Exception as exc:
                st.error(f"Could not answer the question: {exc}")
else:
    st.info("Set up your API keys, choose a PDF or the sample, then build the knowledge base.")
