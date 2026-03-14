import streamlit as st
import chromadb
import cohere
from pypdf import PdfReader
import time
import uuid

# -------------------------------
# Cohere API
# -------------------------------
API_KEY = "K7Hg6OAaGGjjRof7Ui9rBQAM1BpzjDSxvO0jeWHW"  
co = cohere.Client(API_KEY)

# -------------------------------
# ChromaDB
# -------------------------------
chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(
    name="rag_collection"
)

# -------------------------------
# Chat History
# -------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------------
# Extract Text from PDF
# -------------------------------
def extract_text_from_pdf(uploaded_file):

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# -------------------------------
# Split text
# -------------------------------
def split_text(text, chunk_size=500):

    chunks = []

    start = 0

    while start < len(text):

        chunk = text[start:start + chunk_size]

        chunks.append(chunk)

        start += chunk_size

    return chunks


# -------------------------------
# Store documents in ChromaDB
# -------------------------------
def store_document(text):

    chunks = split_text(text)

    batch_size = 5   # small batch to avoid rate limit

    for i in range(0, len(chunks), batch_size):

        batch = chunks[i:i + batch_size]

        try:

            response = co.embed(
                texts=batch,
                model="embed-english-v3.0",
                input_type="search_document"
            )

            embeddings = response.embeddings

            ids = [str(uuid.uuid4()) for _ in batch]

            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=batch
            )

            time.sleep(1)

        except Exception as e:

            st.error(f"Embedding error: {e}")

            time.sleep(3)


# -------------------------------
# Retrieve documents
# -------------------------------
def get_relevant_docs(query, top_k=3):

    response = co.embed(
        texts=[query],
        model="embed-english-v3.0",
        input_type="search_query"
    )

    query_embedding = response.embeddings[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    docs = []

    if results["documents"]:
        docs = results["documents"][0]

    return docs


# -------------------------------
# Generate Answer
# -------------------------------
def generate_answer(query, docs):

    context = "\n".join(docs)

    prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question: {query}

Answer:
"""

    response = co.chat(
        message=prompt,
        max_tokens=200,
        temperature=0.5
    )

    return response.text.strip()


# -------------------------------
# Streamlit UI
# -------------------------------
st.title("📄 START UP INDIA chatbot with Multiple PDFS")

st.write("Upload multiple PDFs and ask questions.")

# -------------------------------
# Upload Multiple PDFs
# -------------------------------
uploaded_files = st.file_uploader(
    "Upload PDF Files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:

    with st.spinner("Processing PDFs..."):

        for file in uploaded_files:

            text = extract_text_from_pdf(file)

            store_document(text)

    st.success(f"{len(uploaded_files)} PDFs uploaded and stored!")


# -------------------------------
# Question Input
# -------------------------------
st.subheader("Ask a Question")

query = st.text_input("You:")

if st.button("Send"):

    if query.strip() == "":
        st.warning("Please enter a question.")

    else:

        docs = get_relevant_docs(query)

        answer = generate_answer(query, docs)

        st.session_state.chat_history.append(("You", query))
        st.session_state.chat_history.append(("Bot", answer))


# -------------------------------
# Display Chat History
# -------------------------------
st.subheader("💬 Chat History")

for role, message in st.session_state.chat_history:

    if role == "You":
        st.markdown(f"**🧑 You:** {message}")

    else:
        st.markdown(f"**🤖 Bot:** {message}")