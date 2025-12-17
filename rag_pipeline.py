import os
import pickle
import time
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings   # ✅ fixed import
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI

# Create the embedding model explicitly
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Load .env file
load_dotenv()

# Load PDF documents
def load_documents(path, is_single_file=False):
    documents = []
    if is_single_file:
        loader = PyPDFLoader(path)
        documents.extend(loader.load())
    else:
        for file_name in os.listdir(path):
            if file_name.endswith(".pdf"):
                loader = PyPDFLoader(os.path.join(path, file_name))
                documents.extend(loader.load())
    return documents

# Split documents
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)

# Create or load FAISS vector store
def create_vector_store(splits, use_cache=True):
    index_path = "vector_store/faiss_index.pkl"

    if use_cache and os.path.exists(index_path):
        with open(index_path, "rb") as f:
            vector_store = pickle.load(f)
    else:
        vector_store = FAISS.from_documents(splits, embeddings)
        if use_cache:
            os.makedirs("vector_store", exist_ok=True)
            with open(index_path, "wb") as f:
                pickle.dump(vector_store, f)

    return vector_store

# Safe run wrapper for handling Gemini free tier limits
def safe_run(qa_chain, query, retries=3, wait_time=30):
    for attempt in range(retries):
        try:
            return qa_chain.run(query)
        except Exception as e:
            if "quota" in str(e).lower() or "429" in str(e):
                print(f"⚠️ Rate limit hit. Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                raise e

# Create QA chain
def create_qa_chain():
    documents = load_documents()
    splits = split_documents(documents)
    vector_store = create_vector_store(splits)

    retriever = vector_store.as_retriever()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.2)

    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    return qa_chain
