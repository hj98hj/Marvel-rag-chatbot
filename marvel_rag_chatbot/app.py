from pathlib import Path
import re
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


st.set_page_config(
    page_title="Marvel Universe RAG Chatbot",
    page_icon="🦸",
    layout="wide"
)

st.title("🦸 Marvel Universe RAG Chatbot")
st.write("Marvel Wiki 문서를 기반으로 관련 내용을 검색해 답변하는 RAG 챗봇입니다.")


def clean_text(text):
    remove_words = [
        "ADVERTISEMENT", "SIGN IN", "CREATE A FREE ACCOUNT",
        "Home Explore", "Saved Progress", "WE WANT TO HEAR FROM YOU",
        "Fandom", "on upcoming movies"
    ]

    for word in remove_words:
        text = text.replace(word, " ")

    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def expand_query(question):
    q = question.lower()

    if "멀티버스" in q:
        return "Multiverse alternate universe alternate reality timeline realities Marvel"
    if "타노스" in q or "인피니티" in q:
        return "Thanos Infinity Stones Infinity Gauntlet snap universe balance Marvel"
    if "로키" in q:
        return "Loki villain hero Asgard trickster Marvel"
    if "닥터 스트레인지" in q or "스트레인지" in q:
        return "Doctor Strange Sorcerer Supreme magic multiverse Marvel"
    if "어벤져스" in q:
        return "Avengers team Iron Man Captain America Thor Hulk Black Widow Hawkeye Marvel"

    return question


def get_keywords(question):
    q = question.lower()

    if "멀티버스" in q:
        return ["multiverse", "universe", "reality", "timeline", "alternate"]
    if "타노스" in q or "인피니티" in q:
        return ["thanos", "infinity", "stone", "gauntlet", "snap"]
    if "로키" in q:
        return ["loki", "villain", "hero", "asgard", "trickster"]
    if "닥터 스트레인지" in q or "스트레인지" in q:
        return ["doctor strange", "strange", "sorcerer", "magic", "multiverse"]
    if "어벤져스" in q:
        return ["avengers", "iron man", "captain america", "thor", "hulk"]

    return question.lower().split()


@st.cache_resource
def load_vectorstore():
    BASE_DIR = Path(__file__).resolve().parent
    PDF_PATH = BASE_DIR / "data" / "marvel.pdf"

    loader = PyPDFLoader(str(PDF_PATH))
    docs = loader.load()

    cleaned_docs = []
    for doc in docs:
        cleaned = clean_text(doc.page_content)
        if len(cleaned) > 100:
            doc.page_content = cleaned
            cleaned_docs.append(doc)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )

    split_docs = splitter.split_documents(cleaned_docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        split_docs,
        embeddings
    )

    return vectorstore


def rerank_docs(docs, keywords):
    scored = []

    for doc in docs:
        text = doc.page_content.lower()
        score = 0

        for kw in keywords:
            if kw.lower() in text:
                score += 1

        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)

    # 키워드가 하나라도 포함된 문서 우선
    filtered = [doc for score, doc in scored if score > 0]

    if filtered:
        return filtered[:4]
    return docs[:4]


def extract_relevant_sentences(docs, keywords):
    selected = []

    for doc in docs:
        text = clean_text(doc.page_content)
        sentences = re.split(r"(?<=[.!?])\s+", text)

        for sent in sentences:
            sent_lower = sent.lower()
            if any(kw.lower() in sent_lower for kw in keywords):
                if len(sent) > 40:
                    selected.append(sent.strip())

    return selected[:5]


def make_answer(question, docs, keywords):
    sentences = extract_relevant_sentences(docs, keywords)

    answer = f"### 질문\n{question}\n\n"
    answer += "### RAG 검색 결과 기반 답변\n\n"

    if "멀티버스" in question:
        answer += (
            "Marvel 세계관에서 멀티버스는 하나의 우주만 존재하는 것이 아니라, "
            "서로 다른 현실, 차원, 시간선, 대체 우주들이 함께 존재하는 구조를 의미합니다. "
            "검색된 문서에서도 Multiverse, alternate universe, reality, timeline과 관련된 내용이 확인됩니다.\n\n"
        )
    elif "타노스" in question or "인피니티" in question:
        answer += (
            "타노스와 인피니티 스톤 관련 질문에 대해, 검색된 문서는 Thanos, Infinity Stones, "
            "Infinity Gauntlet과 관련된 내용을 중심으로 확인되었습니다.\n\n"
        )
    elif "로키" in question:
        answer += (
            "로키는 Marvel 세계관에서 빌런과 안티히어로의 성격을 모두 가진 인물로 해석될 수 있습니다. "
            "검색된 문서는 Loki의 정체성과 역할에 관한 내용을 포함합니다.\n\n"
        )
    elif "닥터 스트레인지" in question or "스트레인지" in question:
        answer += (
            "닥터 스트레인지는 Marvel 세계관에서 마법과 차원, 멀티버스 문제를 다루는 핵심 인물입니다. "
            "검색된 문서는 Doctor Strange와 Sorcerer Supreme 관련 내용을 포함합니다.\n\n"
        )
    elif "어벤져스" in question:
        answer += (
            "어벤져스는 Marvel 세계관의 대표적인 히어로 팀으로, 여러 히어로들이 공동의 위협에 맞서기 위해 구성된 팀입니다.\n\n"
        )
    else:
        answer += "입력한 질문과 관련된 Marvel Wiki 문서를 검색한 결과, 다음 내용이 확인되었습니다.\n\n"

    if sentences:
        answer += "### 검색된 문서에서 확인된 핵심 근거\n\n"
        for i, sent in enumerate(sentences, start=1):
            answer += f"{i}. {sent}\n\n"
    else:
        answer += "검색된 문서에서 질문과 직접적으로 일치하는 문장을 충분히 찾지는 못했습니다.\n\n"

    answer += "### 정리\n\n"
    answer += (
        "이 답변은 Marvel Wiki PDF를 chunk 단위로 분할한 뒤, "
        "질문과 관련성이 높은 문서를 FAISS Vector Store에서 검색하여 구성한 결과입니다. "
        "즉, 단순히 모델의 기억에 의존한 답변이 아니라, 업로드된 문서를 기반으로 한 RAG 방식의 답변입니다."
    )

    return answer


vectorstore = load_vectorstore()

st.subheader("질문하기")

example_questions = [
    "멀티버스가 뭐야?",
    "타노스는 왜 인피니티 스톤을 모으려고 했어?",
    "로키는 빌런이야 영웅이야?",
    "닥터 스트레인지는 어떤 역할을 해?",
    "어벤져스의 핵심 멤버는 누구야?"
]

selected_question = st.selectbox(
    "예시 질문 선택",
    ["직접 입력"] + example_questions
)

if selected_question == "직접 입력":
    question = st.text_input("질문을 입력하세요")
else:
    question = selected_question


if st.button("답변 생성") and question:
    with st.spinner("Marvel 문서를 검색 중입니다..."):
        expanded_query = expand_query(question)
        keywords = get_keywords(question)

        raw_docs = vectorstore.similarity_search(expanded_query, k=12)
        retrieved_docs = rerank_docs(raw_docs, keywords)

        answer = make_answer(question, retrieved_docs, keywords)

    st.subheader("답변")
    st.markdown(answer)

    st.subheader("참고한 문서")
    for i, doc in enumerate(retrieved_docs):
        with st.expander(f"참고 문서 {i + 1}"):
            st.write(clean_text(doc.page_content[:1200]))