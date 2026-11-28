import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests

# --- Page Config & Styling ---
st.set_page_config(page_title="AI Teaching Assistant", page_icon="🎓", layout="centered")

st.markdown("""
    <style>
    .header-box {
        background-color: #1E3A8A;
        color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .header-box h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 1.8rem;
    }
    .header-box p {
        color: #E0E7FF;
        margin: 0.4rem 0 0 0;
        font-size: 0.95rem;
    }
    </style>
    <div class="header-box">
        <h1>🎓 RAG AI Teaching Assistant</h1>
        <p>Ask any question about the Python tutorial series and jump straight to the exact timestamp.</p>
    </div>
""", unsafe_allow_html=True)

# --- Helper Functions ---
@st.cache_resource
def load_embeddings():
    return joblib.load("embeddings.joblib")

def fmt_time(seconds):
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"

def get_video_path(video_number):
    """Find the matching .mp4 file in the videos/ folder by tutorial number."""
    if not os.path.exists("videos"):
        return None
    prefix_padded = f"{int(video_number):02d}_"
    prefix_raw = f"{int(video_number)}_"
    for fname in os.listdir("videos"):
        if fname.endswith(".mp4") and (fname.startswith(prefix_padded) or fname.startswith(prefix_raw)):
            return os.path.join("videos", fname)
    return None

def render_sources(sources):
    """Display referenced timestamps with an embedded video player."""
    with st.expander("📌 Referenced Video Timestamps & Player"):
        for idx, src in enumerate(sources):
            st.markdown(
                f"**Video {src['number']}: {src['title']}** (`{src['start_fmt']} – {src['end_fmt']}`)\n\n"
                f"> {src['text'].strip()}"
            )
            video_path = get_video_path(src["number"])
            if video_path:
                # Show the player directly for the top match, or behind a toggle for others
                if idx == 0:
                    st.video(video_path, start_time=int(src["start"]))
                else:
                    if st.checkbox(f"Play Video {src['number']} at {src['start_fmt']}", key=f"vid_{src['number']}_{int(src['start'])}_{idx}"):
                        st.video(video_path, start_time=int(src["start"]))
            st.divider()

def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    r.raise_for_status()
    return r.json()["embeddings"]

def generate_answer(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })
    r.raise_for_status()
    return r.json()["response"]

# --- Load Vector Store ---
try:
    df = load_embeddings()
except FileNotFoundError:
    st.error("`embeddings.joblib` not found. Run `preprocess_json.py` first.")
    st.stop()

# --- Chat History ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            render_sources(msg["sources"])

# --- Chat Input ---
if query := st.chat_input("Ask a question about the Python tutorials..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching course videos..."):
            try:
                question_embedding = create_embeddings([query])[0]
                similarities = cosine_similarity(
                    np.vstack(df["embedding"]), [question_embedding]
                ).flatten()

                if similarities.max() < 0.35:
                    answer = "I can only answer questions related to the Python tutorial course videos."
                    sources = []
                else:
                    top_k = 5
                    max_indx = similarities.argsort()[::-1][:top_k]
                    new_df = df.loc[max_indx].copy()
                    new_df["start_fmt"] = new_df["start"].apply(fmt_time)
                    new_df["end_fmt"] = new_df["end"].apply(fmt_time)

                    context_json = new_df[
                        ["number", "title", "start_fmt", "end_fmt", "text"]
                    ].to_json(orient="records")

                    prompt = f"""
You are a helpful AI Teaching Assistant for a Python programming video course.
Here are the most relevant video subtitle chunks (with video number, title, start_fmt, end_fmt, and spoken text):
{context_json}

Student Question: "{query}"

Instructions:
- Answer clearly in a natural, human way without mentioning JSON or chunks.
- Tell the student the exact video number, video title, and timestamp (MM:SS) where the topic is taught.
- Briefly summarize what is covered there and guide them to watch that section.
- If the question is unrelated to the course content, politely say you can only answer course-related questions.
"""
                    answer = generate_answer(prompt)
                    sources = new_df[
                        ["number", "title", "start", "start_fmt", "end_fmt", "text"]
                    ].to_dict("records")

                st.markdown(answer)
                if sources:
                    render_sources(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.exceptions.ConnectionError:
                st.error("Could not connect to Ollama. Make sure Ollama is running (`ollama serve`).")
            except Exception as e:
                st.error(f"Error: {e}")