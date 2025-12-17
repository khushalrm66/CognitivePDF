import streamlit as st
import time
import datetime
import csv
import os
import json
from rag_pipeline import load_documents, split_documents, create_vector_store, safe_run
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from PIL import Image
import fitz
import io

# ========== CONFIG ==========
USER_DB = "users.json"
CHAT_DIR = "chat_history"
os.makedirs(CHAT_DIR, exist_ok=True)

# ========== USER FUNCTIONS ==========
def load_users():
    if os.path.exists(USER_DB):
        with open(USER_DB, "r") as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USER_DB, "w") as f:
        json.dump(users, f)

# ========== CHAT HISTORY FUNCTIONS ==========
def load_user_history(username):
    path = os.path.join(CHAT_DIR, f"{username}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_user_history(username, history):
    path = os.path.join(CHAT_DIR, f"{username}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# ========== LOGIN / REGISTER ==========
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "username" not in st.session_state:
    st.session_state.username = None

users = load_users()

if not st.session_state.authenticated:
    st.title("🔑 Welcome to Ask My PDF")
    choice = st.radio("Choose an option", ["Login", "Register"])

    if choice == "Login":
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            if username in users and users[username] == password:
                st.session_state.authenticated = True
                st.session_state.username = username
                st.session_state.chat_history = {username: load_user_history(username)}
                st.success(f"✅ Welcome back, {username}!")
                st.rerun()
            else:
                st.error("❌ Invalid username or password")

    elif choice == "Register":
        new_user = st.text_input("New Username")
        new_pass = st.text_input("New Password", type="password")
        if st.button("Register"):
            if new_user in users:
                st.warning("⚠️ Username already exists. Choose another.")
            else:
                users[new_user] = new_pass
                save_users(users)
                st.success("✅ Registration successful! Please login.")
    st.stop()

# ========== MAIN APP ==========
st.set_page_config(page_title="📘 Ask My PDF | Gemini RAG", page_icon="📘", layout="wide")

username = st.session_state.username
if "chat_history" not in st.session_state:
    st.session_state.chat_history = {username: load_user_history(username)}
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "last_request_time" not in st.session_state:
    st.session_state.last_request_time = 0

# Header + logout
col1, col2 = st.columns([3, 1])
with col1:
    st.title("📘 Ask Questions from PDF")
    st.caption(f"Logged in as **{username}** | Built with Gemini Pro, LangChain, FAISS, HuggingFace")
with col2:
    if st.button("🚪 Logout"):
        st.session_state.authenticated = False
        st.session_state.username = None
        st.session_state.qa_chain = None
        st.session_state.vector_store = None
        st.rerun()

st.markdown("---")

# Upload file
uploaded_file = st.file_uploader("📤 Upload your PDF file", type=["pdf"], key="pdf_upload")

# 3 Column Layout
left, center, right = st.columns([1.3, 2, 1.3])

# --- PDF Processing (only once per upload) ---
if uploaded_file and st.session_state.vector_store is None:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("🔄 Processing PDF (no LLM calls)..."):
        documents = load_documents("temp.pdf", is_single_file=True)
        splits = split_documents(documents)
        st.session_state.vector_store = create_vector_store(splits, use_cache=False)
        st.success("✅ PDF processed successfully! Ready to chat.")

# --- Build QA Chain (only once) ---
if st.session_state.vector_store and st.session_state.qa_chain is None:
    retriever = st.session_state.vector_store.as_retriever()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.2)
    st.session_state.qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# LEFT → PDF PREVIEW (only images)
with left:
    st.subheader("📄 PDF Preview")
    if uploaded_file:
        try:
            doc = fitz.open("temp.pdf")
            for i in range(min(3, len(doc))):
                pix = doc[i].get_pixmap(dpi=100)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                st.image(image, caption=f"Page {i+1}", use_container_width=True)
        except Exception as e:
            st.warning(f"Could not preview PDF: {e}")

# CENTER → Q&A (Gemini called only here)
with center:
    st.subheader("💬 Chat with PDF")
    query = st.text_input("❓ Ask your question:", placeholder="e.g. What is the summary of page 2?")
    if query:
        # Prevent reprocessing same question
        if "last_query" not in st.session_state or st.session_state.last_query != query:
            st.session_state.last_query = query
            cooldown = 30
            now = time.time()
            if now - st.session_state.last_request_time < cooldown:
                wait_time = int(cooldown - (now - st.session_state.last_request_time))
                st.warning(f"⏳ Please wait {wait_time} seconds (Gemini free tier limit).")
            else:
                with st.spinner("🤖 Thinking..."):
                    try:
                        response = safe_run(st.session_state.qa_chain, query)
                        st.session_state.chat_history[username].append((query, response))
                        save_user_history(username, st.session_state.chat_history[username])
                        st.session_state.last_request_time = now
                        st.markdown("### 📘 Answer:")
                        st.success(response)
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
        else:
            st.info("💬 This question was already processed.")

# RIGHT → Chat History (latest first)
with right:
    st.subheader("🧾 Chat History")
    user_history = st.session_state.chat_history[username]
    if user_history:
        for i, (q, a) in enumerate(reversed(user_history)):
            with st.expander(f"❓ Q{i+1}: {q}"):
                st.markdown(f"**Answer:** {a}")

        st.markdown("---")
        export_format = st.radio("Export format", ["Text (.txt)", "CSV (.csv)"], key="export_format")
        download_trigger = st.button("📥 Prepare Chat Log", key="prepare_download")

        if download_trigger:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            if export_format == "Text (.txt)":
                filename = f"{username}_chat_{timestamp}.txt"
                with open(filename, "w", encoding="utf-8") as file:
                    for q, a in user_history:
                        file.write(f"Q: {q}\nA: {a}\n\n")
                with open(filename, "rb") as file:
                    st.download_button("⬇️ Download TXT", file.read(), file_name=filename, key="dl_txt")
            else:
                filename = f"{username}_chat_{timestamp}.csv"
                with open(filename, "w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(["Question", "Answer"])
                    for q, a in user_history:
                        writer.writerow([q, a])
                with open(filename, "rb") as file:
                    st.download_button("⬇️ Download CSV", file.read(), file_name=filename, key="dl_csv")

# --- When no file uploaded ---
if not uploaded_file:
    st.info("⬆️ Please upload a PDF file to begin.")
