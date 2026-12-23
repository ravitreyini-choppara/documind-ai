# DocuMind AI — RAG PDF Assistant

DocuMind AI is a Streamlit application that lets users upload PDF, TXT, and Markdown documents, ask questions, and receive context-grounded answers with retrieved source passages.

## Features

- **RAG pipeline:** document ingestion → overlapping chunks → embeddings → cosine-similarity retrieval → LLM answer generation.
- **Prompt engineering:** explicit grounding constraints, source labels, uncertainty handling, and instructions to treat retrieved text as untrusted data.
- **Source transparency:** inspect the chunks retrieved for each answer.
- **Evaluation starter kit:** a small question set and LLM-as-judge scores for groundedness, relevance, and completeness.
- **Unit tests:** tests for chunking, prompt construction, and retrieval ranking.
- **API key hygiene:** reads `OPENAI_API_KEY` from `.env`; secrets are excluded by `.gitignore`.

## Architecture

```text
PDF / TXT / MD
      |
      v
Text extraction + cleanup
      |
      v
Overlapping chunking
      |
      v
OpenAI text-embedding-3-small
      |
      v
Normalized vectors (in session memory)
      |
User question --> Query embedding
      |                |
      +---- cosine similarity
                       |
                 Top-k chunks
                       |
                       v
          Grounded prompt + context
                       |
                       v
                GPT-4o mini
                       |
                       v
          Answer + inspectable sources
```

## Requirements

- Python 3.10 or newer
- An OpenAI API key with access to the embedding and chat models used in `rag.py`
- Internet access for API requests

API usage may incur charges. Check your provider's current pricing and limits before running the app.

## Run locally

### 1. Download and extract the project

Open a terminal in the extracted `documind-ai` folder.

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the API key

Copy `.env.example` to `.env`, then replace the placeholder:

Windows PowerShell:
```powershell
Copy-Item .env.example .env
```

macOS/Linux:
```bash
cp .env.example .env
```

Edit `.env` so it contains:

```text
OPENAI_API_KEY=your_real_api_key_here
```

Never commit `.env` or paste your API key into source code, screenshots, or GitHub.

### 5. Start the app

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`. Upload `sample_policy.txt` or your own PDF/TXT/MD file and ask a question.

**Note:** scanned PDFs may not contain extractable text. OCR them first. The app keeps its index in Streamlit session memory; uploaded documents are not stored in a permanent vector database.

## Run tests

```bash
python -m unittest discover -s tests -v
```

The unit tests use a fake embedding client and do not require an API key.

## Run the RAG evaluation

After configuring `.env`, run:

```bash
python evaluation.py
```

The script retrieves context, generates answers, and asks an LLM judge to score groundedness, relevance, and completeness from 1–5. It writes `eval_results.json`, which is intentionally ignored by Git.

This is a **starter evaluation**, not a rigorous benchmark. Review answers and judge scores manually. For stronger evaluation, expand the dataset, include expected answers and citation checks, and compare retrieval settings (chunk size, overlap, top-k) against a baseline.

## Prompt and context engineering choices

1. **Context-only answering:** reduce unsupported claims by requiring answers to use retrieved passages only.
2. **Abstention behavior:** explicitly say when the uploaded documents do not contain an answer.
3. **Prompt-injection resistance:** retrieved document content is labelled as untrusted reference data, not instructions.
4. **Source labels:** chunks receive source identifiers so the model can point to evidence.
5. **Low temperature:** uses `temperature=0.1` for more consistent answers.
6. **Evaluation loop:** an evaluation set makes changes easier to compare instead of relying only on anecdotal testing.

These techniques reduce risk but do not guarantee factual accuracy or eliminate prompt injection.

## GitHub publishing steps

1. Create a new empty repository on GitHub named `documind-ai`.
2. Make sure `.env` is not inside the repository, or that it is ignored by `.gitignore`.
3. In a terminal inside this folder, run:

```bash
git init
git add .
git status
```

Review the status. Confirm `.env` is **not** listed, then run:

```bash
git commit -m "Build DocuMind AI RAG assistant"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/documind-ai.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. If Git prompts for authentication, use GitHub's supported sign-in or token flow; do not put credentials in the remote URL.

### Suggested GitHub repository description

> LLM-powered document Q&A using RAG, OpenAI embeddings, context-grounded prompting, source inspection, and an LLM-as-judge evaluation starter kit.

### Suggested portfolio one-liner

> Built a Streamlit-based RAG assistant that answers questions from uploaded documents using semantic retrieval, grounded prompts, source references, and evaluation tests.

## Limitations and next steps

- The index is held in session memory and is rebuilt when the uploaded document set changes.
- Text extraction from scanned PDFs requires OCR.
- Similarity retrieval is a simple baseline; hybrid search or a vector database could improve larger collections.
- Model answers and automated evaluation can be wrong; verify important outputs against the source documents.
- Do not upload confidential or sensitive documents unless you have confirmed that your data handling requirements are met.

## Research paper

Lewis et al., **“Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks”** (NeurIPS 2020): https://arxiv.org/abs/2005.11401

It introduces the RAG approach that combines a retriever with a generator, a foundational pattern for grounding LLM answers in external knowledge.
