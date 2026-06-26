
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()

st.set_page_config(
    page_title="Textile RAG Assistant",
    page_icon="📘",
    layout="wide"
)


# ---------- Premium Background ----------
st.markdown("""
<style>

.stApp{
background:
linear-gradient(
135deg,
#0f172a,
#1e293b,
#0f766e
);

color:white;
}

.main-title{
text-align:center;
font-size:48px;
font-weight:700;

background:
linear-gradient(
90deg,
#ffffff,
#67e8f9
);

-webkit-background-clip:text;
-webkit-text-fill-color:transparent;

margin-bottom:20px;
}

.glass{
background:rgba(255,255,255,0.08);

padding:25px;

border-radius:20px;

backdrop-filter:blur(20px);

border:1px solid rgba(255,255,255,.2);
}

.answer{
padding:18px;

background:rgba(255,255,255,.08);

border-radius:15px;

font-size:18px;

color:white;
}

.stTextInput>div>div>input{
border-radius:15px;
}

</style>
""", unsafe_allow_html=True)


st.markdown(
"<h1 class='main-title'>📘 Textile RAG Assistant</h1>",
unsafe_allow_html=True
)

st.markdown(
"""
<div class='glass'>
Upload your PDF and ask questions naturally.
</div>
""",
unsafe_allow_html=True
)


embeddings = HuggingFaceEmbeddings(
model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def create_vector_db(pdf_file):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp:

        temp.write(pdf_file.read())

        path = temp.name

    loader = PyPDFLoader(path)

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    db = FAISS.from_documents(
        chunks,
        embeddings
    )

    return db


def ask_question(question, vector_db):

    docs = vector_db.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        d.page_content
        for d in docs
    )

    prompt = ChatPromptTemplate.from_template(
"""
You are a smart Textile RAG assistant.

Answer only from context.

If unavailable say:
"I don't know from the provided document."

Context:
{context}

Question:
{question}

Answer:
"""
)

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    chain = prompt | llm

    result = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    return result.content


uploaded = st.file_uploader(
"Upload PDF",
type="pdf"
)

if uploaded:

    if "vector_db" not in st.session_state:

        with st.spinner("Processing PDF..."):

            st.session_state.vector_db = (
                create_vector_db(
                    uploaded
                )
            )

    question = st.text_input(
        "Ask anything from PDF"
    )

    if question:

        with st.spinner(
            "Thinking..."
        ):

            answer = ask_question(
                question,
                st.session_state.vector_db
            )

        st.markdown(
            f"""
<div class='answer'>
{answer}
</div>
""",
unsafe_allow_html=True
)
