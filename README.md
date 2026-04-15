# ⚡ Lumina — Learning Assistant Chatbot

A fully local, privacy-first AI chatbot built with **Flask** + **Hugging Face Transformers** (DialoGPT-medium) and a glassmorphic dark-mode UI styled with Tailwind CSS.

> No paid API keys. No data leaves your machine. Everything runs locally.

---

## 📸 Preview

```
╔══════════════════════════════════════════════════════╗
║  ⚡ LUMINA  │  ● Learning Assistant        [CPU]    ║
╠══════════╦═══════════════════════════════════════════╣
║ Recent   ║                                           ║
║ > Chat 1 ║   ✦  How can I help you learn?           ║
║   Chat 2 ║                                           ║
║          ║   [Explain recursion]  [Neural networks] ║
║          ║   [Quiz: water cycle]  [Feynman method]  ║
║          ║                                           ║
║          ║──────────────────────────────────────────║
║          ║  Ask anything …                    [➤]  ║
╚══════════╩═══════════════════════════════════════════╝
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/lumina-chatbot.git
cd lumina-chatbot
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **GPU users:** Replace the `torch` line in `requirements.txt` with  
> `torch==2.3.0+cu121 --index-url https://download.pytorch.org/whl/cu121`

### 4. Run the server
```bash
python app.py
```

On **first launch** the model (~800 MB) is downloaded automatically from Hugging Face Hub and cached in `~/.cache/huggingface/`. Subsequent starts are fast.

### 5. Open the app
Navigate to **http://localhost:5000** in your browser.

---

## 🏗 Project Structure

```
lumina-chatbot/
├── app.py               # Flask server + model inference logic
├── templates/
│   └── index.html       # Tailwind CSS glassmorphic UI
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## ⚙️ Configuration

All generation parameters live at the top of `app.py`:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `microsoft/DialoGPT-medium` | Any causal-LM on HF Hub |
| `MAX_HISTORY_TURNS` | `6` | Context window depth |
| `MAX_NEW_TOKENS` | `200` | Max tokens per reply |
| `TOP_K` | `50` | Top-k sampling |
| `TOP_P` | `0.92` | Nucleus sampling |
| `TEMPERATURE` | `0.75` | Randomness (0 = deterministic) |

---

## 🔄 Swap the Model

Any Hugging Face causal language model works. Examples:

```python
# Smaller / faster
MODEL_NAME = "microsoft/DialoGPT-small"

# Larger / smarter (requires ~4 GB RAM)
MODEL_NAME = "microsoft/DialoGPT-large"

# Instruction-tuned (much better quality, requires ~14 GB RAM + GPU)
MODEL_NAME = "HuggingFaceH4/zephyr-7b-beta"
```

---

## 🌐 Production Deployment

Use **Gunicorn** instead of the dev server:

```bash
gunicorn -w 1 -b 0.0.0.0:5000 --timeout 120 app:app
```

> Use `-w 1` (single worker) to avoid loading the model multiple times.

---

## 🔮 Future Features

- [ ] **Persistent chat history** — SQLite or PostgreSQL backend so sessions survive server restarts  
- [ ] **Retrieval-Augmented Generation (RAG)** — Upload PDFs/notes and let the model answer questions about them using FAISS or ChromaDB  
- [ ] **Model switcher** — Drop-down in the UI to swap between small / medium / large models at runtime  
- [ ] **Speech input / output** — Integrate Web Speech API for voice queries and text-to-speech replies  
- [ ] **Markdown rendering** — Render code blocks, bullet points, and math from bot responses  
- [ ] **User authentication** — Multi-user support with session isolation using Flask-Login  
- [ ] **Export chat** — Download conversation as Markdown or PDF  
- [ ] **Dark / light theme toggle** — User preference stored in localStorage  
- [ ] **Streaming responses** — Use Server-Sent Events to stream tokens as they are generated (lower perceived latency)  
- [ ] **Docker image** — One-command deployment with `docker compose up`  

---

## 📄 License

MIT — free to use, modify, and share.

---

*Built with ❤️ using Flask, Hugging Face Transformers, and Tailwind CSS.*
