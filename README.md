# Study Notebook

A NotebookLM-style study app. Upload PDFs and get chat, summaries, flashcards, quizzes, mind maps and a two-host audio podcast, all based only on your files. Built with Streamlit and the Gemini API.

## Features

- Fun flow: a happy strawberry Start button, falling stars, an upload step, then floating feature bubbles.
- Sky-blue and white theme with candy-style buttons (🍩 🍪 🍬 🍭 🧁 🍰).

- **Chat**: ask questions; answers come only from your PDFs and cite (file name, page N).
- **Summary**: overview, key points and important terms, with a .txt download.
- **Flashcards**: 2 to 20 cards shown as expanders.
- **Quiz**: 2 to 15 multiple-choice questions, with a score and explanations.
- **Mind map**: Graphviz diagram plus a text outline.
- **Audio**: a podcast between Alex and Sam (gTTS), with mp3 download and script.
- Model picker in the sidebar. The model list is loaded from your API key, so it does not break when model names change.

## How it works

1. PDFs are read page by page with `pypdf` and tagged `[Source: file | Page N]`.
2. The text is kept in `st.session_state` and re-read only when the uploaded files change (all results reset then).
3. Every feature sends the sources plus a strict "use only these sources" instruction to Gemini through one `generate()` function. It tries your chosen model, then up to 2 others, and retries once on 503.

## Run locally

```bash
pip install -r requirements.txt
mkdir -p .streamlit
echo 'GEMINI_API_KEY = "your-key"' > .streamlit/secrets.toml
streamlit run app.py
```

Do not commit `.streamlit/secrets.toml`.

## Deploy on Streamlit Cloud

1. Push `app.py`, `requirements.txt` and `README.md` to a GitHub repo.
2. Go to https://share.streamlit.io, click **Create app**, pick the repo, branch `main`, main file `app.py`.
3. Open **Advanced settings → Secrets** and add: `GEMINI_API_KEY = "your-key"`
4. Click **Deploy**.

## Troubleshooting

- **404 model not found**: pick another model in the sidebar.
- **429 quota**: the free quota for that model is used up; pick another model or wait.
- **503 busy**: Gemini is overloaded; try again in a minute.
- **No readable text**: the PDF is probably scanned images; use a text-based PDF.
