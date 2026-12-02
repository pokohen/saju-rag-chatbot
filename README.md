# 🔮 명리학 RAG 챗봇

`knowledge/` 폴더의 명리학 기초 자료를 먼저 찾아 근거로 붙인 뒤, LangChain과 Claude로 답하는 챗봇입니다.
답변마다 체인의 네 단계(① 자료 찾기 → ② 프롬프트 → ③ 모델 → ④ 파서)를 펼쳐 볼 수 있습니다.

## 파일

| 파일 | 역할 |
|---|---|
| `saju_rag.py` | 자료 찾기, 프롬프트, 체인 (터미널 버전) |
| `app.py` | Streamlit 화면 |
| `chat.py` | RAG 없는 기본 LangChain 챗봇 |
| `knowledge/*.txt` | 명리학 자료. 첫 줄은 `키워드: …`, 나머지는 본문 |
| `vercel_app.py`, `pyproject.toml` | Vercel 배포 설정 |

## 로컬 실행 (Mac)

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env   # ANTHROPIC_API_KEY= 뒤에 키 입력
.venv/bin/python -m streamlit run app.py   # http://127.0.0.1:8503
```

터미널 버전은 `.venv/bin/python saju_rag.py`로 실행합니다.

## 배포

Vercel에 저장소를 연결하고 **Environment Variables**에 `ANTHROPIC_API_KEY`를 등록합니다.

> 명리학은 전통적인 해석 체계입니다. 이 챗봇의 답변은 학습용 참고 자료로만 봐 주세요.
