import streamlit as st
import tempfile
import hashlib
import time
import io
import httpx
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


# =========================
# CONFIG
# =========================
GENAI_API_BASE = "https://genailab.tcs.in/"
GENAI_API_KEY = "sk-AbLiCMEa8yycze9J9Gonjw"
GENAI_MODEL = "azure/genailab-maas-gpt-4o"
AZURE_EMBED_MODEL = "azure/genailab-maas-text-embedding-3-large"  # embedding model

# 🔹 Tiktoken cache setup (to avoid SSL issues when downloading vocab)
# tiktoken_cache_dir = "./token"
tiktoken_cache_dir = "C:\\Projects\\TestProject1\\tiktoken_cache"
# encoding = tiktoken.get_encoding("cl100k_base")
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir
assert os.path.exists(os.path.join(tiktoken_cache_dir, "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"))

# =========================
# UTILITIES
# =========================
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def extract_text_pdf_then_ocr(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    native_texts = [page.get_text() for page in doc]
    joined = "\n".join(native_texts).strip()

    if len(joined) < 200:  # fallback to OCR
        ocr_pages = []
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            ocr_pages.append(pytesseract.image_to_string(img, lang="eng"))
        joined = "\n".join(ocr_pages)

    return joined


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="📄 EchoPulse - Intelligent Sentiment Analyst", layout="wide")

# Heading
st.markdown(
    """
    <h1 style="
        text-align:center; font-weight:800; letter-spacing:0.3px; margin-bottom:6px;
        background: linear-gradient(90deg, #ff6a00, #ee0979, #2196f3, #00c853);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
        EchoPulse - Intelligent Sentiment Analyst
    </h1>
    <p style="text-align:center; color:#666; margin-top:0;">
        <em>See what your customers really feel.</em>
    </p>
    <hr/>
    """,
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    selected_model = st.selectbox(
        "GenAI Model (answering)",
        options=[
            "azure/genailab-maas-gpt-4o",
            "azure/genailab-maas-gpt-4o-mini",
            "azure/genailab-maas-gpt-35-turbo",
            "azure_ai/genailab-maas-Llama-3.3-70B-Instruct",
            "azure_ai/genailab-maas-Phi-4-reasoning",
        ],
        index=0,
    )
    if st.button("Reset session"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.success("Session reset. Re-upload a document.")

# Session state
for key, default in [
    ("doc_hash", None),
    ("vectorstore", None),
    ("embedded", False),
    ("llm", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# LLM init
if st.session_state.llm is None:
    http_client = httpx.Client(verify=False)
    st.session_state.llm = ChatOpenAI(
        model=selected_model,
        openai_api_base=GENAI_API_BASE,
        openai_api_key=GENAI_API_KEY,
        temperature=0.2,
        max_tokens=900,
        http_client=http_client,
    )

# Upload
uploaded = st.file_uploader("📂 Upload your PDF", type=["pdf"])

# Build vectorstore
if uploaded is not None:
    file_bytes = uploaded.read()
    current_hash = sha256_bytes(file_bytes)

    if st.session_state.doc_hash != current_hash:
        st.session_state.doc_hash = current_hash
        st.session_state.vectorstore = None
        st.session_state.embedded = False

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            pdf_path = tmp.name

        t0 = time.time()
        with st.spinner(""):
            st.markdown("<div style='text-align:center; font-size:58px;'>🧠</div>", unsafe_allow_html=True)
            full_text = extract_text_pdf_then_ocr(pdf_path)
        t1 = time.time()
        st.success(f"✅ Text prepared in {t1 - t0:.2f} s")

        if not full_text.strip():
            st.error("❌ Could not extract any text from the PDF.")
            st.stop()

        # Chunk & embed with Azure embeddings
        t2 = time.time()
        with st.spinner(""):
            st.markdown("<div style='text-align:center; font-size:58px;'>⚡</div>", unsafe_allow_html=True)
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_text(full_text)
            if not chunks:
                st.error("❌ No chunks produced from the text.")
                st.stop()

            embedder = OpenAIEmbeddings(
                model=AZURE_EMBED_MODEL,
                openai_api_base=GENAI_API_BASE,
                openai_api_key=GENAI_API_KEY,
                http_client=httpx.Client(verify=False),
            )
            st.session_state.vectorstore = Chroma.from_texts(chunks, embedding=embedder)
            st.session_state.embedded = True
        t3 = time.time()
        st.success(f"✅ Indexed & embedded in {t3 - t2:.2f} s")

# Q&A
if st.session_state.embedded and st.session_state.vectorstore is not None:
    st.subheader("💬 Ask your question")
    question = st.text_input("Ask anything about this document…")

    if question:
        thinking = st.empty()
        thinking.markdown("<div style='text-align:center; font-size:64px;'>🤔</div>", unsafe_allow_html=True)
        tqa0 = time.time()

        broad_markers = ["what is the document all about", "what is the context", "overall", "summary", "purpose", "why we use it"]
        is_broad = any(m in question.lower() for m in broad_markers)

        try:
            docs = st.session_state.vectorstore.similarity_search(question, k=10 if is_broad else 4)
        except Exception:
            docs = []

        context = "\n\n".join([d.page_content for d in docs]) if docs else "No context found in document."

        prompt = (
            "You are a precise and reliable RAG assistant for a customer-focused retail organization. "
            "Your role is to perform **sentiment analysis** on customer feedback strictly based on the provided context.\n\n"
            "Important Guidelines:\n"
            "- Answer **ONLY** using the context provided. Do **not** generate or infer facts that are not explicitly present.\n"
            "- If the answer is not available in the context, respond with: \"I do not find relevant information in the context.\"\n"
            "- Never assume product details, customer intent, or outcomes beyond the data.\n\n"
            "Search Flexibility:\n"
            "- You can search feedback based on:\n"
            "  • **Customer ID** (most precise)\n"
            "  • **Customer Name**\n"
            "  • **Product Category**\n"
            "  • Or a combination of **Customer Name + Product Category**\n\n"
            "- If multiple customers share the **same name**, return:\n"
            "  • The **number of matching customers**\n"
            "  • A list of their **Customer IDs**\n"
            "  • A message instructing the user to refine the search using **Customer ID** for accurate results\n\n"
            "Duplicate Feedback Handling:\n"
            "- If a customer (by **Customer ID**) has submitted multiple feedback entries:\n"
            "  • Show each entry as a **separate block**\n"
            "  • Include the **date**, **product category**, and **individual sentiment analysis** for each\n\n"
            "For each feedback entry, return:\n"
            "- The **Sentiment Level**: Positive, Negative, or Neutral\n"
            "- A **Sentiment Satisfaction Score** from 0.0 (least satisfied) to 1.0 (fully satisfied)\n"
            "- An appropriate **response tone and suggestion** based on the sentiment level\n\n"
            "Response Tone Guide (based on sentiment level):\n"
            "- **Positive Feedback (Score: 0.8 - 1.0)**: Reinforce satisfaction, show appreciation, and recommend related products to enhance the customer’s experience.\n"
            "- **Neutral Feedback (Score: 0.4 - 0.79)**: Acknowledge politely and offer small suggestions or improvements.\n"
            "- **Negative Feedback (Score: 0.0 - 0.39)**: Express empathy, avoid blame, suggest a practical replacement or resolution, and encourage continued engagement.\n\n"
            "Keep responses:\n"
            "- Clear, concise, and professionally written\n"
            "- Friendly and aligned with our brand's customer-first tone\n"
            "- Highlight key insights in **bold** for better readability\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )




        try:
            result = st.session_state.llm.invoke(prompt)
            answer_text = result.content if hasattr(result, "content") else str(result)
        except Exception as e:
            answer_text = f"❌ Failed to get answer from GenAI API: {e}"

        tqa1 = time.time()
        thinking.empty()

        st.markdown(
            f"""
            <div style="background:#f4faff; padding:16px; border:1px solid #dbe9ff; border-radius:12px;">
                <b>Answer:</b><br>{answer_text}
            </div>
            <div style="text-align:right; color:#888; font-size:12px; margin-top:6px;">
                ⏱️ {tqa1 - tqa0:.2f} s
            </div>
            """,
            unsafe_allow_html=True,
        )

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align:center; font-style:italic; color:#777;'>"
    "“Turn feedback into action.”<br>"
    "“Powered by team Pragya_Pulse.”"
    "</p>",
    unsafe_allow_html=True,
)