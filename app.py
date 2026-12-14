import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI, RateLimitError, AuthenticationError

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("Upload a PDF, ask a question, and get an answer taken only from the document, with the source passages shown.")
st.warning("Privacy: the passages sent with your question go to a free third-party LLM service. Do not upload private or confidential documents.")

client = OpenAI(
    api_key=st.secrets["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
LLM_MODEL = "openai/gpt-oss-120b"
MAX_QUESTIONS = 10
MAX_PAGES = 30
MAX_CHARS = 100000

with st.sidebar:
    st.header("Settings")
    min_score = st.slider("Minimum match score", 0.0, 1.0, 0.20, 0.01)
    top_k = st.slider("Passages sent to the model", 1, 5, 3)
    chunk_size = st.slider("Chunk size (characters)", 300, 1500, 800, 50)
    st.caption("Raise the minimum score to get fewer but better matches. A smaller chunk size gives more precise passages, a bigger one gives more context.")
    st.divider()
    questions_left = None


@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def make_chunks(text, size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if len(piece) > 50:
            chunks.append(piece)
        start += max(size - overlap, 1)
    return chunks


@st.cache_data(show_spinner="Reading and indexing the PDF...")
def build_index(text, size):
    overlap = size // 5
    chunks = make_chunks(text, size, overlap)
    vecs = load_embedder().encode(chunks)
    return chunks, vecs


def retrieve(question, chunks, vecs, k):
    q = load_embedder().encode(question)
    scores = util.cos_sim(q, vecs)[0]
    best = scores.argsort(descending=True)[:k]
    return [(float(scores[int(i)]), chunks[int(i)]) for i in best]


if "count" not in st.session_state:
    st.session_state.count = 0

with st.sidebar:
    st.metric("Questions used", f"{st.session_state.count} / {MAX_QUESTIONS}")

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is not None:
    try:
        reader = PdfReader(uploaded)
        pages = [p.extract_text() or "" for p in reader.pages[:MAX_PAGES]]
        text = "\n".join(pages)[:MAX_CHARS]
    except Exception:
        st.error("Could not read this PDF. Try another file.")
        st.stop()

    if len(text.strip()) < 100:
        st.error("This PDF has almost no readable text. It may be a scan (a picture of text).")
        st.stop()

    chunks, vecs = build_index(text, chunk_size)
    st.caption(f"Read {min(len(reader.pages), MAX_PAGES)} page(s), split into {len(chunks)} passages.")

    question = st.text_input("Ask a question about the document:", max_chars=300)

    if st.button("Ask") and question.strip():
        if st.session_state.count >= MAX_QUESTIONS:
            st.warning("Question limit reached for this session. Refresh the page to start again.")
        else:
            hits = retrieve(question, chunks, vecs, top_k)
            st.caption(f"Best match score: {hits[0][0]:.2f} (minimum needed: {min_score:.2f})")
            used = [h for h in hits if h[0] >= min_score]

            if not used:
                st.info("I could not find anything relevant to this question in the document. Try rephrasing, or lower the minimum score in the sidebar.")
            else:
                context = "\n\n".join(
                    f"[Passage {n + 1}] {chunk}" for n, (score, chunk) in enumerate(used)
                )
                system = (
                    "You answer questions using ONLY the passages provided. "
                    "If the answer is not in the passages, reply exactly: "
                    "'I could not find this in the document.' "
                    "Mention which passage number you used. Keep the answer under 100 words."
                )
                user = f"Passages:\n{context}\n\nQuestion: {question}"
                try:
                    with st.spinner("Thinking..."):
                        response = client.chat.completions.create(
                            model=LLM_MODEL,
                            max_tokens=300,
                            temperature=0,
                            messages=[
                                {"role": "system", "content": system},
                                {"role": "user", "content": user},
                            ],
                        )
                    st.session_state.count += 1
                    st.subheader("Answer")
                    st.markdown(response.choices[0].message.content)
                    with st.expander("Source passages"):
                        for n, (score, chunk) in enumerate(used):
                            st.markdown(f"**Passage {n + 1}** (score {score:.2f})")
                            st.write(chunk)
                except RateLimitError:
                    st.error("The free service is rate-limited. Please try again in a minute.")
                except AuthenticationError:
                    st.error("The API key was rejected. Check the key in secrets.toml.")
                except Exception as e:
                    st.error(f"Something went wrong: {e}")
else:
    st.info("Upload a PDF to begin.")

st.caption("It answers only from the uploaded document, but small models can still make mistakes, so check the source passages.")