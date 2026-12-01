# Simple RAG pipeline: scrape pages, split, store in Chroma, ask Gemini.
# Based on Keerti Purswani's "Simplest RAG" tutorial, using Gemini instead of OpenAI.

import os
os.environ.setdefault("USER_AGENT", "simple-rag-student-project")

import bs4
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DB_DIR = "chroma_db"

with open("urls.txt") as f:
    urls = [line.strip() for line in f if line.strip() and not line.startswith("#")]

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

if os.path.exists(DB_DIR):
    # index already built on an earlier run
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
else:
    # 1. load the web pages, keeping only headings, paragraphs and list items
    loader = WebBaseLoader(
        web_paths=urls,
        bs_kwargs={"parse_only": bs4.SoupStrainer(["h1", "h2", "h3", "p", "li"])},
    )
    docs = loader.load()
    print("pages loaded:", len(docs))

    # 2. split into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    print("chunks:", len(chunks))

    # 3. embed the chunks and save them in Chroma
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# same wording as the rlm/rag-prompt prompt used in the tutorial
prompt = ChatPromptTemplate.from_template(
    """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
Question: {question}
Context: {context}
Answer:"""
)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    while True:
        question = input("\nQuestion (press Enter to quit): ").strip()
        if not question:
            break

        # print the filled prompt once so we can see what is sent to the model
        if os.getenv("SHOW_PROMPT") == "1":
            context = format_docs(retriever.invoke(question))
            print(prompt.invoke({"question": question, "context": context}).to_string())

        print("\nAnswer:", rag_chain.invoke(question))
        sources = {d.metadata["source"] for d in retriever.invoke(question)}
        print("Sources:", ", ".join(sources))
