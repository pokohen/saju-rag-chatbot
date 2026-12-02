"""LangChain으로 만든 콘솔 챗봇입니다. 이전 대화를 기억하며 Claude와 이야기해요."""

import os
import sys

from anthropic import AnthropicError
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ① .env 파일에서 ANTHROPIC_API_KEY를 읽어요.
load_dotenv()
if not os.getenv("ANTHROPIC_API_KEY"):
    raise SystemExit(".env 파일의 ANTHROPIC_API_KEY= 뒤에 키를 넣고 다시 실행하세요.")

# ② 프롬프트 양식: 역할 설명 + 이전 대화 + 새 질문
prompt = ChatPromptTemplate.from_messages([
    ("system", "너는 친절한 파이썬 선생님이야. 초보자도 알아듣게 쉬운 한국어로 짧게 답해."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

# ③ 모델: 질문을 Claude에 보내고 답을 받아요.
model = ChatAnthropic(model="claude-opus-5-5", max_tokens=2000, timeout=60)

# ④ 체인: 양식 → 모델 → 문자열로 정리
chain = prompt | model | StrOutputParser()


def read_question():
    """한글 입력 중 깨진 글자 조각이 섞여도 멈추지 않도록 입력을 받아요."""
    try:
        import readline  # noqa: F401  화살표·지우기 키로 한글을 고칠 때 더 안정적이에요.
    except ImportError:
        pass
    sys.stdin.reconfigure(encoding="utf-8", errors="ignore")  # 깨진 조각은 버려요.
    return input("나: ").strip()


history = []  # 지금까지 주고받은 대화를 모아 둬요.
print("Claude 챗봇입니다. 끝내려면 'exit'을 입력하세요.\n")

while True:
    question = read_question()
    if question.lower() in ("exit", "quit", "종료"):
        print("대화를 마칩니다.")
        break
    if not question:
        continue

    try:
        answer = chain.invoke({"history": history, "question": question})
    except AnthropicError as error:
        print(f"Claude 응답을 받지 못했어요: {error}\n")
        continue

    print(f"Claude: {answer}\n")
    # 다음 질문 때 이전 대화를 함께 보내도록 기록해 둬요.
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))
