
import streamlit as st
import tiktoken
import os
import tempfile

from loguru import logger

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


# Tokenizer
tokenizer = tiktoken.get_encoding("cl100k_base")


def main():

    st.set_page_config(
        page_title="Streamlit_Rag",
        page_icon="📚"
    )

    st.title("_Private Data :red[Q/A Chat]_ 📚")

    # Session State
    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "안녕하세요! 업로드한 문서에 대해 질문해주세요!"
            }
        ]

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = False

    # Sidebar
    with st.sidebar:

        uploaded_files = st.file_uploader(
            "Upload your files",
            type=["pdf", "docx", "pptx"],
            accept_multiple_files=True
        )

        google_api_key = st.text_input(
            "Google API Key",
            key="chatbot_api_key",
            type="password"
        )

        process = st.button("Process")

    # Document Processing
    if process:

        if not google_api_key:
            st.warning("Google API Key를 입력해주세요.")
            st.stop()

        if not uploaded_files:
            st.warning("파일을 업로드해주세요.")
            st.stop()

        os.environ["GOOGLE_API_KEY"] = google_api_key

        with st.spinner("문서를 처리하고 있습니다..."):

            files_text = get_text(uploaded_files)

            text_chunks = get_text_chunks(files_text)

            vectorstore = get_vectorstore(text_chunks)

            st.session_state.retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 3,
                    "fetch_k": 5
                }
            )

            st.session_state.processComplete = True
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "문서 처리가 완료되었습니다! 질문해주세요."
                }
            ]

        st.success("문서 처리가 완료되었습니다.")

    # Display Chat History
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User Query
    if query := st.chat_input("질문을 입력해주세요."):

        if st.session_state.retriever is None:
            st.warning("먼저 문서를 업로드하고 Process를 실행해주세요.")
            st.stop()

        st.session_state.messages.append(
            {"role": "user", "content": query}
        )

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    history = []

                    for message in st.session_state.messages[:-1]:

                        if message["role"] == "user":
                            history.append(
                                HumanMessage(content=message["content"])
                            )

                        elif message["role"] == "assistant":
                            history.append(
                                AIMessage(content=message["content"])
                            )

                    # 1. 질문 재구성
                    contextualize_prompt = ChatPromptTemplate.from_messages([
                        (
                            "system",
                            """대화 기록과 최신 질문을 참고하여
                            독립적으로 이해할 수 있는 질문으로 바꾸세요.
                            답변하지 말고 질문만 출력하세요."""
                        ),
                        MessagesPlaceholder("chat_history"),
                        ("human", "{input}")
                    ])

                    # Gemini
                    llm = ChatGoogleGenerativeAI(
                        model="gemini-3.5-flash-lite",
                        temperature=0
                    )

                    contextualize_chain = (
                        contextualize_prompt
                        | llm
                        | StrOutputParser()
                    )

                    standalone_question = contextualize_chain.invoke({
                        "chat_history": history,
                        "input": query
                    })

                    # 2. 문서 검색
                    docs = st.session_state.retriever.invoke(
                        standalone_question
                    )

                    context = "\n\n".join(
                        doc.page_content for doc in docs
                    )

                    # 3. 답변 생성
                    answer_prompt = ChatPromptTemplate.from_messages([
                        (
                            "system",
                            """당신은 문서 기반 질문 답변 도우미입니다.

                            아래 문맥을 참고하여 질문에 답변하세요.
                            문맥에 없는 정보는 추측하지 마세요.
                            한국어로 답변하세요.

                            문맥:
                            {context}
                            """
                        ),
                        MessagesPlaceholder("chat_history"),
                        ("human", "{input}")
                    ])

                    answer_chain = (
                        answer_prompt
                        | llm
                        | StrOutputParser()
                    )

                    response = answer_chain.invoke({
                        "context": context,
                        "chat_history": history,
                        "input": query
                    })

                    st.markdown(response)

                    # 4. Source Documents
                    with st.expander("참고 문서 확인"):

                        for i, doc in enumerate(docs):

                            st.markdown(
                                f"**참고 문서 {i+1}**"
                            )

                            st.write(
                                doc.metadata.get("source", "Unknown")
                            )

                            st.caption(
                                doc.page_content[:500]
                            )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response
                        }
                    )

                except Exception as e:

                    logger.exception(e)
                    st.error(f"오류가 발생했습니다: {e}")


# Token Length
def tiktoken_len(text):

    tokens = tokenizer.encode(text)

    return len(tokens)


# Load Documents
def get_text(docs):

    doc_list = []

    for doc in docs:

        file_name = doc.name
        suffix = os.path.splitext(file_name)[1].lower()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(doc.getvalue())
            temp_path = temp_file.name

        try:

            if suffix == ".pdf":
                loader = PyPDFLoader(temp_path)

            elif suffix == ".docx":
                loader = Docx2txtLoader(temp_path)

            elif suffix == ".pptx":
                loader = UnstructuredPowerPointLoader(temp_path)

            else:
                continue

            documents = loader.load()

            # 원본 파일명 유지
            for document in documents:
                document.metadata["source"] = file_name

            doc_list.extend(documents)

            logger.info(f"Upload: {file_name}")

        finally:

            if os.path.exists(temp_path):
                os.remove(temp_path)

    return doc_list


# Split Documents
def get_text_chunks(text):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len
    )

    chunks = text_splitter.split_documents(text)

    return chunks


# Vector Store
def get_vectorstore(text_chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vectordb = FAISS.from_documents(
        text_chunks,
        embeddings
    )

    return vectordb


if __name__ == "__main__":
    main()
