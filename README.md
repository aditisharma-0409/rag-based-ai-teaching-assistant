# 🎓 RAG-Based AI Teaching Assistant

A 100% local, offline-capable Retrieval-Augmented Generation (RAG) Teaching Assistant built for an 18-video Python programming tutorial series. Instead of manually scrubbing through hours of recorded lectures, students can ask questions in plain English, receive grounded answers with exact `MM:SS` timestamp citations, and watch the referenced video segment directly inside the app.

## ✨ Key Features
- **4-Stage Local Pipeline:** Automated audio extraction (`FFmpeg`), timestamped transcription (`OpenAI Whisper`), batched semantic embeddings (`Ollama bge-m3`), and grounded Q&A (`Ollama llama3.2`).
- **Semantic Search:** Uses cosine similarity over 1024-dimensional dense vectors to match conceptual queries even without exact keyword overlap.
- **Hallucination Guardrail:** Automatically rejects out-of-scope questions using a `< 0.35` cosine similarity threshold before invoking the LLM.
- **Click-to-Play Timestamp Player:** Interactive Streamlit UI with expandable source cards and an embedded HTML5 video player cued to the exact start second.
- **Zero API Cost & Full Privacy:** Runs entirely on a local machine via Ollama.

## 🛠️ Tech Stack
- **Language & UI:** Python 3.13, Streamlit
- **Media & ASR:** FFmpeg, OpenAI Whisper
- **Local AI Models:** Ollama (`bge-m3`, `llama3.2`)
- **Vector Search & Storage:** NumPy, Pandas, scikit-learn, Joblib

## 🚀 Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pull local Ollama models
ollama pull bge-m3
ollama pull llama3.2

# 3. Run the pipeline
python videos_to_mp3.py
python mp3_to_json.py
python preprocess_json.py
streamlit run app.py
