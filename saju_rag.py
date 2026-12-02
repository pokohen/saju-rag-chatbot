"""명리학 자료(knowledge 폴더)를 먼저 찾아 근거로 붙여 Claude에게 묻는 RAG 챗봇입니다.

SHOW_STEPS가 True이면 체인의 네 단계(자료 찾기 → 프롬프트 → 모델 → 파서)를
하나씩 실행하면서 각 단계에서 무엇이 오갔는지 화면에 보여 줘요.
"""

import os
import sys
from pathlib import Path

from anthropic import AnthropicError
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

KNOWLEDGE_DIR = Path(__file__).with_name("knowledge")
TOP_K = 2          # 질문 하나에 붙일 자료 개수
MIN_SCORE = 2      # 이 점수보다 낮으면 우연히 겹친 것으로 보고 빼요.
SHOW_STEPS = True  # False로 바꾸면 단계 설명 없이 답만 보여 줘요.
console = Console()  # 터미널에 색과 상자를 그려 주는 도구예요.


def load_documents():
    """knowledge 폴더의 .txt 파일을 읽어요. 첫 줄은 '키워드: ...', 나머지는 본문이에요."""
    documents = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.txt")):
        first_line, _, body = path.read_text(encoding="utf-8").partition("\n")
        keywords = [word.strip() for word in first_line.removeprefix("키워드:").split(",") if word.strip()]
        documents.append({"name": path.stem, "keywords": keywords, "text": body.strip()})
    return documents


DOCUMENTS = load_documents()


def score_documents(question):
    """자료마다 질문과 겹친 키워드를 찾고 점수를 매겨요. 긴 키워드일수록 점수가 높아요.
    ('사주팔자'가 겹친 건 '사' 한 글자가 겹친 것보다 확실한 단서니까요.)"""
    results = []
    for doc in DOCUMENTS:
        matched = [word for word in doc["keywords"] if word in question]
        results.append({"doc": doc, "matched": matched, "score": sum(len(word) for word in matched)})
    results.sort(key=lambda item: item["score"], reverse=True)
    return results


def search(question):
    """점수가 기준 이상인 자료 가운데 위에서 TOP_K개를 골라요."""
    passed = [item["doc"] for item in score_documents(question) if item["score"] >= MIN_SCORE]
    return passed[:TOP_K]


def add_context(inputs):
    """① RAG 단계: 자료를 찾아 '근거(context)'로 만들어 다음 단계로 넘겨요."""
    found = search(inputs["question"])
    if found:
        context = "\n\n".join(doc["text"] for doc in found)
    else:
        context = "관련 자료를 찾지 못했습니다."
    return {**inputs, "context": context}


prompt = ChatPromptTemplate.from_messages([
    ("system",
     "너는 명리학 기초를 알려 주는 선생님이야. 쉬운 한국어로 짧게 답해.\n"
     "아래 '근거'에 있는 내용을 바탕으로 답하고, 근거에 없는 내용은 지어내지 말고 자료에 없다고 말해.\n"
     "명리학은 전통적인 해석 체계이므로 운명을 단정하거나 겁주는 말은 하지 마.\n\n"
     "근거:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
parser = StrOutputParser()


# ── 단계별 화면 ─────────────────────────────────────────────

def show_search(question):
    console.rule("[bold cyan]① 자료 찾기 (RAG)[/bold cyan]", align="left")
    console.print("[dim]모델을 부르기 전에 [bold]내 코드[/bold]가 질문 속 단어로 knowledge 자료를 골라요.[/dim]")
    results = [item for item in score_documents(question) if item["score"] > 0]
    if not results:
        console.print("  겹치는 키워드가 있는 자료가 없어요. → 근거 없이 질문을 보내요.\n")
        return
    table = Table(show_header=True, header_style="bold")
    table.add_column("자료")
    table.add_column("겹친 키워드")
    table.add_column("점수", justify="right")
    table.add_column("결과")
    chosen = {doc["name"] for doc in search(question)}
    for item in results:
        name = item["doc"]["name"]
        if name in chosen:
            verdict = "[green]✅ 근거로 사용[/green]"
        elif item["score"] < MIN_SCORE:
            verdict = f"[dim]기준({MIN_SCORE}점) 미달[/dim]"
        else:
            verdict = f"[dim]상위 {TOP_K}개 밖[/dim]"
        table.add_row(name, ", ".join(item["matched"]), str(item["score"]), verdict)
    console.print(table)
    console.print()


def short(text, limit=300):
    return text if len(text) <= limit else text[:limit] + f"… [dim](이하 {len(text) - limit}자 생략)[/dim]"


def show_prompt(messages):
    console.rule("[bold cyan]② 프롬프트 완성 (ChatPromptTemplate)[/bold cyan]", align="left")
    console.print("[dim]양식의 빈칸 {context}, {history}, {question}을 채워 Claude에게 보낼 메시지 목록을 만들었어요.[/dim]")
    labels = {"system": ("system · 역할, 규칙, 근거", "yellow"),
              "human": ("human · 사용자", "green"),
              "ai": ("ai · 이전 Claude 답변", "magenta")}
    history_count = len(messages) - 2  # 맨 앞 system과 맨 뒤 새 질문을 뺀 나머지
    for index, message in enumerate(messages):
        if 0 < index < len(messages) - 1:
            if index == 1:
                console.print(f"  [dim]… 이전 대화 {history_count}개 메시지도 함께 보내요 (그래서 앞의 대화를 기억해요)[/dim]")
            continue
        title, color = labels.get(message.type, (message.type, "white"))
        console.print(Panel(short(message.content), title=title, title_align="left", border_style=color))
    console.print()


def show_model(message):
    console.rule("[bold cyan]③ 모델 호출 (ChatAnthropic)[/bold cyan]", align="left")
    console.print("[dim]메시지 목록을 Anthropic API 형식으로 바꿔 보내고, 답을 AIMessage로 받아요.[/dim]")
    thoughts = [block.get("thinking", "") for block in message.content
                if isinstance(block, dict) and block.get("type") == "thinking"]
    thoughts = [text for text in thoughts if text.strip()]
    if thoughts:
        console.print(Panel("\n\n".join(thoughts), title="💭 Claude의 생각 과정 (요약본)",
                            title_align="left", border_style="yellow"))
    else:
        console.print("  💭 이번 질문은 따로 생각 과정 없이 바로 답했어요.")
    usage = message.usage_metadata or {}
    meta = message.response_metadata or {}
    stop = meta.get("stop_reason")
    stop_text = {"end_turn": "답을 스스로 끝냄", "max_tokens": "길이 제한에 걸려 잘림"}.get(stop, stop)
    console.print(
        f"  모델 [bold]{meta.get('model', '?')}[/bold] · "
        f"보낸 토큰 [bold]{usage.get('input_tokens', '?')}[/bold] · "
        f"받은 토큰 [bold]{usage.get('output_tokens', '?')}[/bold] · "
        f"종료 이유 [bold]{stop_text}[/bold]\n"
    )


def show_answer(answer):
    if SHOW_STEPS:
        console.rule("[bold cyan]④ 답 정리 (StrOutputParser)[/bold cyan]", align="left")
        console.print("[dim]AIMessage에서 생각 부분은 빼고 답 글자만 꺼냈어요.[/dim]")
    # Claude가 쓴 마크다운(굵은 글씨, 목록 등)을 서식으로 보여 줘요.
    console.print(Panel(Markdown(answer), title="Claude", title_align="left",
                        border_style="magenta", padding=(1, 2)))
    console.print()


# ── 실행 ───────────────────────────────────────────────────

def read_question():
    """한글 입력 중 깨진 글자 조각이 섞여도 멈추지 않도록 입력을 받아요."""
    try:
        import readline  # noqa: F401  화살표·지우기 키로 한글을 고칠 때 더 안정적이에요.
    except ImportError:
        pass
    sys.stdin.reconfigure(encoding="utf-8", errors="ignore")  # 깨진 조각은 버려요.
    return input("나: ").strip()


def ask(model, history, question):
    inputs = {"history": history, "question": question}
    if not SHOW_STEPS:
        # 평소에는 이 한 줄이면 돼요. 아래 else 부분을 한 번에 해 주는 거예요.
        chain = RunnableLambda(add_context) | prompt | model | parser
        with console.status("[magenta]Claude가 생각하는 중…[/magenta]", spinner="dots"):
            return chain.invoke(inputs)

    # 체인의 부품을 하나씩 직접 실행하면서 중간 결과를 보여 줘요.
    show_search(question)
    with_context = RunnableLambda(add_context).invoke(inputs)  # ①
    prompt_value = prompt.invoke(with_context)                  # ②
    show_prompt(prompt_value.to_messages())
    with console.status("[magenta]Claude가 생각하는 중…[/magenta]", spinner="dots"):
        message = model.invoke(prompt_value)                    # ③
    show_model(message)
    return parser.invoke(message)                               # ④


def main():
    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit(".env 파일의 ANTHROPIC_API_KEY= 뒤에 키를 넣고 다시 실행하세요.")

    # display="summarized": Claude가 답하기 전에 생각한 과정을 요약해서 돌려받아요.
    model = ChatAnthropic(model="claude-opus-5-5", max_tokens=4000, timeout=120,
                          thinking={"type": "adaptive", "display": "summarized"})

    history = []
    console.print(Panel(
        f"자료 [bold]{len(DOCUMENTS)}개[/bold]를 읽었어요. 끝내려면 [bold]exit[/bold]을 입력하세요.\n"
        f"단계 설명 보기: [bold]{'켜짐' if SHOW_STEPS else '꺼짐'}[/bold] (saju_rag.py의 SHOW_STEPS)",
        title="🔮 명리학 RAG 챗봇", border_style="cyan", padding=(1, 2),
    ))
    while True:
        question = read_question()
        if question.lower() in ("exit", "quit", "종료"):
            console.print("[cyan]대화를 마칩니다. 👋[/cyan]")
            break
        if not question:
            continue
        try:
            answer = ask(model, history, question)
        except AnthropicError as error:
            console.print(Panel(str(error), title="⚠️  응답을 받지 못했어요", border_style="red"))
            continue
        show_answer(answer)
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=answer))


if __name__ == "__main__":
    main()
