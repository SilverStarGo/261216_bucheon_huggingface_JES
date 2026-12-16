# 261216_bucheon_huggingface_JES

🛋️ 방 인테리어 상상 — 방을 고르면 AI가 인테리어 상상도를 그리고, 추가 질문으로 그 방을 계속 고쳐 주는 웹 서비스
방 종류와 스타일을 고르면 AI가 인테리어 상상도, 색 조합, 쇼핑 리스트, 꾸미기 팁을 만들어 줍니다. 결과 아래 입력창에 "소파를 남색으로 바꿔줘"처럼 적으면 방은 그대로 두고 요청한 부분만 고친 이미지가 이어서 나옵니다.

## 기능
- 방 설정: 방 종류 8가지, 스타일 10가지(북유럽·미니멀·한옥 감성·게이머 등), 메인 색 8가지, 예산(10만~500만 원), 추가 요청(예: `고양이를 키워요`) 선택
- AI 인테리어 상상도: 한국어 설정을 DeepSeek-V3.2가 자세한 영어 프롬프트로 바꾸고, FLUX.1이 1024×768 이미지로 그림
- 추가 질문으로 이어서 고치기: `소파를 남색 벨벳으로 바꿔줘`, `벽에 액자를 걸어줘`처럼 적으면 FLUX.1-Kontext가 방 구조는 그대로 두고 요청한 부분만 수정 (계속 질문하면 수정 1 → 수정 2 … 로 이어짐)
- 처음 vs 지금 비교: 처음 그림과 마지막으로 고친 그림을 나란히 보여 줌
- 컬러 팔레트: 어울리는 색 3~4개를 색 견본과 색 코드(#RRGGBB)로 표시
- 추천 쇼핑 리스트: 가구·소품과 예상 가격, 고르는 팁 + 예산 대비 합계 막대 (수정하면 리스트도 함께 바뀜, 예산을 넘으면 경고)
- 꾸미기 팁, 이미지 저장 버튼, 여러 방을 모아 보는 갤러리
- 그림 품질 선택: 빠르게(FLUX.1-schnell, 약 3초) / 고화질(FLUX.1-dev)

## 파일 구성
```
261216_bucheon_huggingface_JES/
├── app.py                  # Streamlit 웹 서비스 코드
├── requirements.txt        # 필요한 라이브러리 목록
├── README.md               # 설명서
├── screenshot.jpg          # 실행 화면 (처음 상상도)
├── screenshot_edit.jpg     # 실행 화면 (추가 질문으로 고친 뒤 비교)
├── sample_cat_studio.jpg   # 결과 예시 이미지
├── .gitignore              # .env 등 레포 제외 목록
└── .env                    # HF 토큰 (직접 만들기, 레포에 없음)
```

## 설치
```
git clone https://github.com/SilverStarGo/261216_bucheon_huggingface_JES.git
cd 261216_bucheon_huggingface_JES
pip install -r requirements.txt
```
- 필요한 라이브러리 : `huggingface_hub`, `python-dotenv`, `streamlit` (Python 3.11에서 테스트)

## HF 토큰 설정 (HF_TOKEN)
1. [huggingface.co](https://huggingface.co) → **Settings → Access Tokens** → **Create new token**으로 토큰을 발급받습니다. (`hf_`로 시작, Read 권한)
2. 이 폴더에 `.env` 파일을 만들고 아래 내용을 넣습니다.
```
HF_TOKEN=본인의_허깅페이스_토큰
```
- `.env` 파일은 `.gitignore`에 등록되어 있어 레포에 올라가지 않습니다.
- 모델은 허깅페이스 서버(Inference Providers)에서 실행되어 크레딧을 사용합니다. 크레딧을 다 쓰면 `402` 오류가 나고 화면에 안내 문구가 나옵니다.

## 실행
```
streamlit run app.py
```
- 브라우저에서 `http://localhost:8501`이 열립니다.
- 왼쪽에서 방을 설정하고 **✨ 새 방 상상하기**를 누릅니다. (약 15~25초)
- 결과가 나오면 아래 입력창에 바꾸고 싶은 점을 적고 Enter를 누릅니다. (한 번에 약 20~30초)
- ▶ 실행 버튼(`python app.py`)으로는 화면이 뜨지 않으니 꼭 `streamlit run`으로 실행합니다.

## 동작 흐름도 (Flowchart)
```mermaid
flowchart TD
    A[왼쪽에서 방 종류·스타일·색·예산·추가 요청 선택] --> B[✨ 새 방 상상하기]
    B --> C[DeepSeek-V3.2<br/>콘셉트 · 영어 프롬프트 · 색 · 쇼핑 리스트 · 팁을 JSON으로]
    C --> D[FLUX.1 글자→이미지<br/>처음 상상도]
    D --> E[화면 출력<br/>이미지 · 컬러 팔레트 · 쇼핑 리스트 · 예산 막대 · 팁]
    E --> F{추가 질문 입력?}
    F -->|예: 소파를 남색으로 바꿔줘| G[DeepSeek-V3.2<br/>영어 수정 지시문 + 바뀐 쇼핑 리스트]
    G --> H[FLUX.1-Kontext 이미지→이미지<br/>가장 최근 그림에서 요청한 부분만 수정]
    H --> I[수정 N 이미지 + 처음 vs 지금 비교]
    I --> E
    F -->|새 방 상상하기| A
```

## 실행 화면
처음 상상도 — 거실 · 북유럽 · 화이트·베이지 · 100만 원 · "책이 많고 창문이 커요"

![실행 화면](screenshot.jpg)

추가 질문 "소파를 남색 벨벳으로 바꿔주고 벽에 액자를 걸어줘" → 처음 vs 지금 비교, 쇼핑 리스트도 함께 수정

![추가 질문 실행 화면](screenshot_edit.jpg)

결과 예시 — 원룸 자취방 · 북유럽 · 세이지 그린 · "고양이를 키워요"

![결과 예시](sample_cat_studio.jpg)

## 사용 모델
| 모델 | 역할 |
|---|---|
| **deepseek-ai/DeepSeek-V3.2** (Inference Providers) | 한국어 설정 → 인테리어 계획 JSON + 영어 프롬프트, 추가 질문 → 영어 수정 지시문 + 바뀐 쇼핑 리스트 |
| **black-forest-labs/FLUX.1-schnell** (fal-ai) | 글자 → 이미지, 빠른 상상도 (기본) |
| **black-forest-labs/FLUX.1-dev** (fal-ai) | 글자 → 이미지, 고화질 상상도 |
| **black-forest-labs/FLUX.1-Kontext-dev** (fal-ai) | 이미지 → 이미지, 방은 그대로 두고 요청한 부분만 수정 |

### 챗봇에게 준 지침 (system prompt)
`app.py`의 `SYSTEM_PROMPT`(처음 방 만들기)와 `EDIT_PROMPT`(추가 질문으로 고치기)에 있습니다.
```
너는 10년 경력의 친절한 인테리어 디자이너야.
사용자가 고른 방 종류, 스타일, 메인 색, 예산, 추가 요청을 보고 방 인테리어를 제안해줘.
반드시 JSON 모양으로만 대답해줘. (title, concept, prompt_en, colors, items, tips)
- items의 price 합계가 사용자의 예산을 넘지 않게 해줘.
- 한국에서 쉽게 살 수 있는 현실적인 물건과 가격으로 추천해줘.
```
- AI가 JSON으로 대답하게 해서, 색 견본·표·합계·예산 경고는 파이썬이 직접 계산하고 그립니다.
- AI가 추천한 가격은 참고용이라 실제 가격과 다를 수 있습니다.
