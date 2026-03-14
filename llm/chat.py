import streamlit as st
import chromadb
import cohere
from pypdf import PdfReader
import time
import uuid

# Set page config
st.set_page_config(
    page_title="START UP INDIA Chatbot",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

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
# Add Bootstrap and Custom CSS
# -------------------------------

st.markdown("""
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
<style>
.stApp {
    background: url('https://thestanlee.com/wp-content/uploads/2023/10/Business-Startups.png') no-repeat center center fixed;
    background-size: cover;
    color: white;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.main .block-container {
    background: rgba(0, 0, 0, 0.4);
    padding: 2rem;
    border-radius: 15px;
    margin: 1rem;
    box-shadow: 0 10px 30px rgba(0,0,0,0.5);
}
.jumbotron {
    background: linear-gradient(135deg, rgba(0,123,255,0.8), rgba(102,126,234,0.8));
    border-radius: 15px;
    padding: 2rem;
    margin-bottom: 2rem;
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
}
.display-4 {
    font-weight: 700;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
}
.lead {
    font-size: 1.2rem;
    opacity: 0.9;
}
.card {
    background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 10px;
    margin-bottom: 1.5rem;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.card:hover {
    transform: translateY(-5px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
}
.card-header {
    background: rgba(0, 123, 255, 0.8);
    border-bottom: 1px solid rgba(255, 255, 255, 0.2);
    color: white;
    font-weight: 600;
}
.stTextInput > div > div > input {
    background: rgba(255, 255, 255, 0.95) !important;
    color: #333 !important;
    border: 2px solid #007bff !important;
    border-radius: 25px !important;
    padding: 10px 20px !important;
    font-size: 16px !important;
    transition: border-color 0.3s ease;
}
.stTextInput > div > div > input:focus {
    border-color: #0056b3 !important;
    box-shadow: 0 0 0 0.2rem rgba(0, 123, 255, 0.25) !important;
}
.stButton > button {
    background: linear-gradient(45deg, #007bff, #0056b3) !important;
    color: white !important;
    border: none !important;
    border-radius: 25px !important;
    padding: 10px 30px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    transform: scale(1.05);
    box-shadow: 0 5px 15px rgba(0,123,255,0.4);
}
.stFileUploader > div > div > div {
    background: rgba(255, 255, 255, 0.9) !important;
    border: 2px dashed #007bff !important;
    border-radius: 15px !important;
    padding: 20px !important;
    transition: border-color 0.3s ease;
}
.stFileUploader > div > div > div:hover {
    border-color: #0056b3 !important;
}
.chat-container {
    max-height: 400px;
    overflow-y: auto;
    padding: 1rem;
    background: rgba(255, 255, 255, 0.05);
    border-radius: 10px;
    margin-bottom: 1rem;
}
.chat-message {
    margin: 15px 0;
    padding: 15px;
    border-radius: 20px;
    position: relative;
    animation: fadeIn 0.5s ease-in;
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}
.user-message {
    background: linear-gradient(135deg, #007bff, #0056b3);
    color: white;
    text-align: right;
    margin-left: 20%;
    box-shadow: 0 4px 15px rgba(0,123,255,0.3);
}
.bot-message {
    background: rgba(255, 255, 255, 0.9);
    color: #333;
    text-align: left;
    margin-right: 20%;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
}
.badge {
    font-size: 0.8em;
}
.alert {
    border-radius: 10px;
    border: none;
}
.alert-success {
    background: rgba(40, 167, 69, 0.8);
    color: white;
}
.alert-warning {
    background: rgba(255, 193, 7, 0.8);
    color: #333;
}
.alert-info {
    background: rgba(23, 162, 184, 0.8);
    color: white;
}
</style>
""", unsafe_allow_html=True)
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
st.markdown("""
<div class="container-fluid">
    <div class="row justify-content-center">
        <div class="col-md-10">
            <div class="jumbotron bg-transparent text-white text-center mt-4">
                <h1 class="display-4"><i class="fas fa-rocket"></i> START UP INDIA Chatbot</h1>
                <p class="lead">Upload PDFs related to startup businesses and get AI-powered answers to your questions.</p>
                <span class="badge bg-primary">Powered by Cohere & ChromaDB</span>
                <div class="mt-3">
                    <img src="https://chatgpt.com/backend-api/estuary/content?id=file_00000000872471fa8bfea43dc0701e58&ts=492606&p=fs&cid=1&sig=02dcfd9511d63ddefa231af361e1a52ac0550e5221e9a38cb32afef85da8865d&v=0" 
                         alt="Startup Illustration" 
                         class="img-fluid rounded" 
                         style="max-height: 200px; width: auto;">
                </div>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="container-fluid"><div class="row justify-content-center"><div class="col-md-10">', unsafe_allow_html=True)

# -------------------------------
# Upload Multiple PDFs
# -------------------------------
st.markdown("""
<div class="card">
    <div class="card-header">
        <i class="fas fa-upload"></i> Upload PDF Files
    </div>
    <div class="card-body">
""", unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    "Choose PDF files to upload",
    type="pdf",
    accept_multiple_files=True,
    help="Select multiple PDF documents related to startup businesses.",
    label_visibility="collapsed"
)

if uploaded_files:
    with st.spinner("Processing PDFs..."):
        for file in uploaded_files:
            text = extract_text_from_pdf(file)
            store_document(text)
    st.markdown(f"""
    <div class="alert alert-success" role="alert">
        <i class="fas fa-check-circle"></i> {len(uploaded_files)} PDFs uploaded and processed successfully!
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div></div>', unsafe_allow_html=True)

# -------------------------------
# Question Input
# -------------------------------
st.markdown("""
<div class="card">
    <div class="card-header">
        <i class="fas fa-question-circle"></i> Ask a Question
    </div>
    <div class="card-body">
""", unsafe_allow_html=True)

query = st.text_input("Enter your question here:", placeholder="e.g., What are the key challenges for startups in India?", label_visibility="collapsed")

col1, col2 = st.columns([4, 1])
with col1:
    pass
with col2:
    send_clicked = st.button("🚀 Send", key="send_button", help="Click to get an answer", use_container_width=True)

if send_clicked:
    if query.strip() == "":
        st.markdown("""
        <div class="alert alert-warning" role="alert">
            <i class="fas fa-exclamation-triangle"></i> Please enter a question.
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("Generating answer..."):
            docs = get_relevant_docs(query)
            answer = generate_answer(query, docs)
        st.session_state.chat_history.append(("You", query))
        st.session_state.chat_history.append(("Bot", answer))

st.markdown('</div></div>', unsafe_allow_html=True)

# -------------------------------
# Display Chat History
# -------------------------------
st.markdown("""
<div class="card">
    <div class="card-header">
        <i class="fas fa-comments"></i> Chat History
    </div>
    <div class="card-body">
""", unsafe_allow_html=True)

if st.session_state.chat_history:
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for role, message in st.session_state.chat_history:
        if role == "You":
            st.markdown(f"""
            <div class="chat-message user-message">
                <strong><i class="fas fa-user"></i> You:</strong><br>{message}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="chat-message bot-message">
                <strong><i class="fas fa-robot"></i> Bot:</strong><br>{message}
            </div>
            """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="alert alert-info" role="alert">
        <i class="fas fa-info-circle"></i> No chat history yet. Ask a question to start!
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div></div></div></div></div>', unsafe_allow_html=True)