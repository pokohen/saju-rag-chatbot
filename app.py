"""명리학 RAG 챗봇의 Streamlit 화면입니다.

자료 찾기, 프롬프트, 체인 부품은 saju_rag.py의 것을 그대로 가져다 쓰고,
이 파일은 '화면'만 맡아요. 실행: streamlit run app.py
"""

import os

import streamlit as st
from anthropic import AnthropicError
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from saju_rag import DOCUMENTS, MIN_SCORE, TOP_K, add_context, parser, prompt, score_documents, search

st.set_page_config(page_title="명리학 RAG 챗봇", page_icon="🔮")
load_dotenv()

EXAMPLES = ["사주팔자가 뭐야?", "오행의 상생 관계 알려줘", "정관이랑 편관 차이는?", "1995년생은 무슨 띠야?"]


@st.cache_resource
def get_model():
    # 화면이 다시 그려질 때마다 모델을 새로 만들지 않도록 한 번만 만들어 둬요.
    return ChatAnthropic(model="claude-opus-5-5", max_tokens=4000, timeout=120,
                         thinking={"type": "adaptive", "display": "summarized"})


def run_steps(question, history):
    """체인의 네 단계를 하나씩 실행하고, 화면에 보여 줄 중간 결과를 모아요."""
    inputs = {"history": history, "question": question}
    with_context = RunnableLambda(add_context).invoke(inputs)      # ① 자료 찾기
    prompt_value = prompt.invoke(with_context)                      # ② 프롬프트 완성
    message = get_model().invoke(prompt_value)                      # ③ 모델 호출
    answer = parser.invoke(message)                                 # ④ 답 정리

    chosen = {doc["name"] for doc in search(question)}
    search_rows = []
    for item in score_documents(question):
        if item["score"] == 0:
            continue
        name = item["doc"]["name"]
        if name in chosen:
            verdict = "✅ 근거로 사용"
        elif item["score"] < MIN_SCORE:
            verdict = f"기준({MIN_SCORE}점) 미달"
        else:
            verdict = f"상위 {TOP_K}개 밖"
        search_rows.append({"자료": name, "겹친 키워드": ", ".join(item["matched"]),
                            "점수": item["score"], "결과": verdict})

    thoughts = [block.get("thinking", "") for block in message.content
                if isinstance(block, dict) and block.get("type") == "thinking"]
    usage = message.usage_metadata or {}
    meta = message.response_metadata or {}
    steps = {
        "search": search_rows,
        "messages": [(m.type, m.content) for m in prompt_value.to_messages()],
        "thinking": "\n\n".join(t for t in thoughts if t.strip()),
        "model": meta.get("model", "?"),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "stop_reason": meta.get("stop_reason", "?"),
    }
    return answer, steps


def show_steps(steps):
    """답변 아래 '어떻게 답했는지' 펼치기 상자에 네 단계를 보여 줘요."""
    with st.expander("🔍 어떻게 답했는지 보기"):
        st.markdown("**① 자료 찾기 (RAG)** · 모델을 부르기 전에 *내 코드*가 질문 속 단어로 자료를 골라요.")
        if steps["search"]:
            st.dataframe(steps["search"], hide_index=True, width="stretch")
        else:
            st.caption("겹치는 키워드가 있는 자료가 없어서 근거 없이 질문을 보냈어요.")

        st.markdown("**② 프롬프트 완성 (ChatPromptTemplate)** · Claude가 실제로 받은 글 전체예요.")
        labels = {"system": "🟨 system · 역할, 규칙, 근거", "human": "🟩 human · 사용자", "ai": "🟪 ai · 이전 Claude 답변"}
        for role, content in steps["messages"]:
            st.caption(labels.get(role, role))
            st.code(content, language=None, wrap_lines=True)

        st.markdown("**③ 모델 호출 (ChatAnthropic)** · 메시지를 Anthropic API 형식으로 보내고 답을 받아요.")
        if steps["thinking"]:
            st.info(steps["thinking"], icon="💭")
            st.caption("Claude가 답하기 전에 생각한 과정의 요약본이에요.")
        else:
            st.caption("💭 이번 질문은 따로 생각 과정 없이 바로 답했어요.")
        col1, col2, col3 = st.columns(3)
        col1.metric("보낸 토큰", steps["input_tokens"])
        col2.metric("받은 토큰", steps["output_tokens"])
        stop_text = {"end_turn": "스스로 끝냄", "max_tokens": "길이 제한"}.get(steps["stop_reason"], steps["stop_reason"])
        col3.metric("종료 이유", stop_text)
        st.caption(f"모델: {steps['model']}")

        st.markdown("**④ 답 정리 (StrOutputParser)** · 생각 부분은 빼고 답 글자만 꺼내 위 말풍선에 보여 줬어요.")


# ── 사이드바 ───────────────────────────────────────────────
with st.sidebar:
    st.header("🔮 명리학 RAG 챗봇")
    st.caption("knowledge 폴더의 자료를 먼저 찾아 근거로 붙여서 Claude에게 물어봐요.")
    show_detail = st.toggle("단계 설명 보기", value=True, help="답변마다 ①~④ 단계를 펼쳐 볼 수 있어요.")
    if st.button("대화 지우기", width="stretch"):
        st.session_state.turns = []
        st.rerun()
    st.divider()
    st.subheader(f"📚 자료 {len(DOCUMENTS)}개")
    for doc in DOCUMENTS:
        with st.expander(doc["name"]):
            st.caption("키워드: " + ", ".join(doc["keywords"]))
            st.write(doc["text"])

# ── 본문 ───────────────────────────────────────────────────
st.title("🔮 명리학 RAG 챗봇")

if not os.getenv("ANTHROPIC_API_KEY", "").strip():
    st.error("`.env` 파일의 `ANTHROPIC_API_KEY=` 뒤에 키를 넣고 앱을 다시 실행하세요.")
    st.stop()

# 화면은 버튼을 누를 때마다 위에서부터 다시 그려지므로, 대화는 session_state에 저장해 둬요.
if "turns" not in st.session_state:
    st.session_state.turns = []  # [{"role": "user"/"assistant", "content": ..., "steps": ...}]

if not st.session_state.turns:
    st.caption("이런 질문으로 시작해 보세요.")
    cols = st.columns(2)
    for index, example in enumerate(EXAMPLES):
        if cols[index % 2].button(example, width="stretch"):
            st.session_state.pending = example
            st.rerun()

for turn in st.session_state.turns:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("steps") and show_detail:
            show_steps(turn["steps"])

question = st.chat_input("명리학에 대해 물어보세요") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)

    # 이전 대화를 LangChain 메시지로 바꿔서 함께 보내요. (그래야 앞의 대화를 기억해요.)
    history = [HumanMessage(content=t["content"]) if t["role"] == "user" else AIMessage(content=t["content"])
               for t in st.session_state.turns]

    with st.chat_message("assistant"):
        try:
            with st.spinner("자료를 찾고 Claude가 생각하는 중…"):
                answer, steps = run_steps(question, history)
        except AnthropicError:
            st.error("Claude 응답을 받지 못했어요. API 키와 인터넷 연결을 확인하세요.")
            st.stop()
        st.markdown(answer)
        if show_detail:
            show_steps(steps)

    st.session_state.turns.append({"role": "user", "content": question})
    st.session_state.turns.append({"role": "assistant", "content": answer, "steps": steps})
