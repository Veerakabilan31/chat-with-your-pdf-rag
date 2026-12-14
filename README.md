# Chat with your PDF (RAG App)

**[Try the live app](your-app-link-here)**

Upload a PDF, ask a question, and get an answer taken only from the document, with the source passages and similarity scores shown so you can check it.

## How it works (RAG = Retrieval-Augmented Generation)
1. The PDF text is cut into overlapping chunks (default 800 characters)
2. Each chunk is converted into an embedding (384 numbers) with all-MiniLM-L6-v2
3. The question is embedded the same way, and cosine similarity finds the best chunks
4. Chunks below a minimum score are dropped. If nothing passes, the app says it found nothing and does not call the LLM
5. The best chunks are sent to an LLM (Groq, llama-3.1-8b-instant) with the instruction to answer ONLY from them
6. The answer is shown with the source passages

## Controls (sidebar)
- Minimum match score, number of passages sent, chunk size

## What I learned
- On Day 7 my chatbot invented a PyTorch course when I asked it to quiz me on my own projects, because it had no way to know them. RAG fixes this by putting the real text into the prompt.
- Chunking matters: too small loses context, too big mixes topics. Overlap keeps sentences from being cut in half.
- A threshold is needed because search always returns a "best" result. My test question "What is the capital of France?" scored [your France score], so I set the minimum to [your choice].
- Without the document, the model asked for more context instead of guessing. With the document, it answered correctly and named the passage it used.
- Showing sources makes answers checkable.

## Safety limits
- 30 pages and 100,000 characters per upload, 300 characters per question, 10 questions per session
- The API key is stored in Streamlit secrets, never in the code

## Limitations
- Scanned PDFs (pictures of text) cannot be read
- Small model: it can still make mistakes, so check the source passages
- Tables and multi-column layouts may be extracted badly
- The threshold was chosen from a few tests, not a large evaluation
- Passages are sent to a free third-party LLM service, so do not upload private documents

## Run locally
1. pip install -r requirements.txt
2. Create .streamlit/secrets.toml containing: GROQ_API_KEY = "your_key"
3. streamlit run app.py

## Tools
Python, pypdf, sentence-transformers, PyTorch (CPU), Groq API (OpenAI-compatible SDK), Streamlit
