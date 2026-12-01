# Simple RAG with Gemini

This is the first of my two RAG implementations for the Generative AI assignment. It follows Keerti Purswani's video "Simplest RAG Explanation with Working Code". The video uses OpenAI; I used Google Gemini because it has a free API tier.

The program scrapes a few Wikipedia pages on water resources (listed in `urls.txt`), splits them into chunks, stores the embeddings in a Chroma database and then answers questions using only the retrieved chunks.

## How it works

1. `WebBaseLoader` downloads each page. A BeautifulSoup strainer keeps only the headings, paragraphs and list items so menus and footers are dropped.
2. `RecursiveCharacterTextSplitter` cuts the text into chunks of 1000 characters with 200 characters of overlap.
3. Each chunk is embedded with `gemini-embedding-001` and saved in Chroma (the `chroma_db` folder). This only happens on the first run.
4. For each question the 4 most similar chunks are retrieved.
5. The chunks and the question are put into the prompt and `gemini-2.5-flash` writes the answer.

## Setup

You need Python 3.10 or newer and a Gemini API key from https://aistudio.google.com/apikey.

```
git clone https://github.com/Abdullah0915/simple-rag-gemini.git
cd simple-rag-gemini
python -m venv venv
venv\Scripts\activate          (on Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your key in it.

## Running

```
python rag.py
```

The first run takes a little longer because it builds the index. After that you can type questions, for example:

- What is a qanat?
- How does drip irrigation save water?
- What is integrated water resources management?

To see the full prompt that is sent to Gemini, set `SHOW_PROMPT=1` before running (`set SHOW_PROMPT=1` on Windows).

If you change `urls.txt`, delete the `chroma_db` folder so the index is rebuilt.

## Dependencies

langchain, langchain-community, langchain-text-splitters, langchain-google-genai, langchain-chroma, beautifulsoup4 and python-dotenv (see `requirements.txt`).
