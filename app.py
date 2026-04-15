"""
Learning Assistant Chatbot - Flask Backend
==========================================
Handles model loading, chat sessions, and async inference
using DialoGPT-medium from Hugging Face Transformers.
"""

import uuid
import logging
from threading import Lock
from flask import Flask, request, jsonify, render_template
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── App Setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "change-me-before-deploying"

# ── Model Config ───────────────────────────────────────────────────────────────
MODEL_NAME = "microsoft/DialoGPT-medium"
MAX_HISTORY_TURNS = 6       # keep last N user+bot turn pairs in context
MAX_NEW_TOKENS    = 200
TOP_K             = 50
TOP_P             = 0.92
TEMPERATURE       = 0.75
NO_REPEAT_NGRAM   = 3

# ── Globals ────────────────────────────────────────────────────────────────────
tokenizer  = None
model      = None
model_lock = Lock()          # one inference at a time (thread-safe)

# In-memory session store  { session_id: [{"role": ..., "text": ...}, ...] }
sessions: dict[str, list] = {}


# ── Model Loading ──────────────────────────────────────────────────────────────
def load_model() -> None:
    """Download (first run) and load DialoGPT into memory."""
    global tokenizer, model
    logger.info(f"Loading model '{MODEL_NAME}' — this may take a minute on first run …")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model     = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        model.eval()
        logger.info("Model loaded successfully ✓")
    except Exception as exc:
        logger.error(f"Model loading failed: {exc}")
        raise


# ── Inference Helper ───────────────────────────────────────────────────────────
def generate_reply(session_id: str, user_text: str) -> str:
    """
    Build a DialoGPT-style prompt from history, run inference,
    and return the bot's reply as a plain string.
    """
    if model is None or tokenizer is None:
        raise RuntimeError("Model is not loaded yet.")

    # Retrieve / init conversation history
    history = sessions.setdefault(session_id, [])

    # Append user turn
    history.append({"role": "user", "text": user_text})

    # Build token ids from the last MAX_HISTORY_TURNS turns
    recent = history[-(MAX_HISTORY_TURNS * 2):]
    input_ids = None
    for turn in recent:
        encoded = tokenizer.encode(
            turn["text"] + tokenizer.eos_token,
            return_tensors="pt"
        )
        input_ids = encoded if input_ids is None else torch.cat([input_ids, encoded], dim=-1)

    # Guard against oversized context (max 1 000 tokens for speed)
    if input_ids is not None and input_ids.shape[-1] > 1000:
        input_ids = input_ids[:, -1000:]

    # Inference (thread-safe)
    with model_lock:
        output_ids = model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_k=TOP_K,
            top_p=TOP_P,
            temperature=TEMPERATURE,
            no_repeat_ngram_size=NO_REPEAT_NGRAM,
        )

    # Decode only the newly generated tokens
    reply_ids  = output_ids[:, input_ids.shape[-1]:]
    reply_text = tokenizer.decode(reply_ids[0], skip_special_tokens=True).strip()

    if not reply_text:
        reply_text = "I'm not sure how to respond to that. Could you rephrase?"

    # Append bot turn to history
    history.append({"role": "bot", "text": reply_text})
    sessions[session_id] = history

    return reply_text


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    """Serve the chat UI."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    POST /api/chat
    Body: { "session_id": str, "message": str }
    Returns: { "reply": str } or { "error": str }
    """
    data = request.get_json(silent=True) or {}

    session_id = data.get("session_id", "").strip()
    user_msg   = data.get("message", "").strip()

    if not session_id:
        session_id = str(uuid.uuid4())
    if not user_msg:
        return jsonify({"error": "Message cannot be empty."}), 400

    try:
        reply = generate_reply(session_id, user_msg)
        return jsonify({"reply": reply, "session_id": session_id})
    except RuntimeError as exc:
        logger.error(f"Inference error: {exc}")
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        logger.exception("Unexpected error during generation")
        return jsonify({"error": "Something went wrong. Please try again."}), 500


@app.route("/api/new_session", methods=["POST"])
def new_session():
    """Create a fresh session and return its ID."""
    sid = str(uuid.uuid4())
    sessions[sid] = []
    return jsonify({"session_id": sid})


@app.route("/api/history/<session_id>", methods=["GET"])
def get_history(session_id: str):
    """Return the conversation history for a given session."""
    history = sessions.get(session_id, [])
    return jsonify({"history": history})


@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    """List all active session IDs (for the sidebar)."""
    summaries = []
    for sid, turns in sessions.items():
        # First user message as the session title
        first_user = next((t["text"] for t in turns if t["role"] == "user"), "New chat")
        summaries.append({"session_id": sid, "title": first_user[:40]})
    return jsonify({"sessions": summaries[:20]})  # cap at 20 for the sidebar


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    # debug=False in production; use a proper WSGI server (gunicorn) for deployment
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
