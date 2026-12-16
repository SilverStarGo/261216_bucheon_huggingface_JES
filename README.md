# 🛋️ 방 인테리어 상상 (AI Interior Imagine)

Hugging Face 모델로 만든 웹 서비스입니다. 방 종류와 스타일을 고르면 AI가 인테리어 상상도를 그리고, 색 조합·쇼핑 리스트·꾸미기 팁까지 알려 줍니다.
DeepSeek-V3.2(LLM)가 인테리어 계획과 영어 프롬프트를 만들고, FLUX.1(이미지 생성)이 그 프롬프트로 상상도를 그립니다.

## 주요 기능

- 방 설정: 방 종류 8가지, 스타일 10가지(북유럽·미니멀·한옥 감성·게이머 등), 메인 색 8가지, 예산(10만~500만 원) 선택
- 추가 요청 반영: `고양이를 키워요`, `책이 많아요`처럼 한국어로 적으면 그림과 추천 물건에 함께 반영
- AI 인테리어 상상도: 한국어 설정을 AI가 자세한 영어 프롬프트로 바꿔서 FLUX.1로 1024×768 이미지 생성
- 컬러 팔레트: 어울리는 색 3~4개를 색 견본과 색 코드(#RRGGBB)로 보여 줌
- 추천 쇼핑 리스트: 가구·소품 4~6개와 예상 가격, 고르는 팁 + 예산 대비 합계 막대
- 꾸미기 팁: 바로 따라 할 수 있는 팁 3개
- 그림 품질 선택: 빠르게(FLUX.1-schnell, 약 3초) / 고화질(FLUX.1-dev)
- 이미지 저장과 갤러리: 결과 이미지 다운로드, 여러 번 만든 결과를 갤러리로 비교

## 챗봇에게 준 지침 (system prompt)

```
너는 10년 경력의 친절한 인테리어 디자이너야.
사용자가 고른 방 종류, 스타일, 메인 색, 예산, 추가 요청을 보고 방 인테리어를 제안해줘.
반드시 아래 JSON 모양으로만 대답하고, JSON 밖에는 아무 글도 쓰지 마.
(title, concept, prompt_en, colors, items, tips)
규칙:
- colors는 3~4개, items는 4~6개, tips는 3개.
- items의 price 합계가 사용자의 예산을 넘지 않게 해줘.
- 한국에서 쉽게 살 수 있는 현실적인 물건과 가격으로 추천해줘.
- 추가 요청이 있으면 prompt_en과 items에 꼭 반영해줘.
```
> 전체 지침은 `app.py`의 `SYSTEM_PROMPT`에 있습니다. AI가 JSON으로 대답하게 해서 파이썬이 색 견본·표·합계를 정확하게 그립니다.

## 실행 화면
![실행 화면](screenshot.jpg)

### 결과 예시 — 원룸 자취방 · 북유럽 · 세이지 그린 · 100만 원 · "고양이를 키워요"
![결과 예시](sample_cat_studio.jpg)

## 설치
```
git clone https://github.com/SilverStarGo/261216_bucheon_huggingface_JES.git
cd 261216_bucheon_huggingface_JES
pip install -r requirements.txt
```

## API 키(토큰) 설정
1. [huggingface.co](https://huggingface.co) → **Settings → Access Tokens**에서 토큰을 발급받습니다. (`hf_`로 시작)
2. 이 폴더에 `.env` 파일을 만들고 아래 내용을 넣습니다.
```
HF_TOKEN=본인의_허깅페이스_토큰
```
> `.env` 파일은 `.gitignore`에 등록되어 있어 레포에 올라가지 않습니다.
> 서버 실행(Inference Providers)은 무료 크레딧을 사용합니다. 다 쓰면 `402` 오류가 나고 화면에 안내 문구가 나옵니다.

## 실행
```
streamlit run app.py
```
브라우저에서 `http://localhost:8501`이 열립니다. 왼쪽에서 방을 설정하고 **✨ 인테리어 상상하기**를 누르면 됩니다. (한 번에 약 15~25초)

## 동작 흐름도
```mermaid
flowchart TD
    A[왼쪽에서 방 종류·스타일·색·예산·추가 요청 선택] --> B[✨ 인테리어 상상하기]
    B --> C[DeepSeek-V3.2에 설정 보내기]
    C --> D[JSON으로 받기<br/>콘셉트 · 영어 프롬프트 · 색 · 쇼핑 리스트 · 팁]
    D --> E[영어 프롬프트를 FLUX.1에 보내기]
    E --> F[인테리어 상상도 이미지 받기]
    F --> G[화면에 이미지 · 컬러 팔레트 · 쇼핑 리스트 · 예산 막대 · 팁 출력]
    G --> H[갤러리에 저장 → 다시 만들어 비교]
    H --> A
```

## 사용 모델
- **deepseek-ai/DeepSeek-V3.2** (Hugging Face Inference Providers) : 한국어 설정 → 인테리어 계획 JSON + 영어 프롬프트
- **black-forest-labs/FLUX.1-schnell** (fal-ai) : 빠른 이미지 생성 (기본)
- **black-forest-labs/FLUX.1-dev** (fal-ai) : 고화질 이미지 생성

## 파일 구성
```
261216_bucheon_huggingface_JES/
├── app.py                  # Streamlit 웹 서비스 코드
├── requirements.txt        # 필요한 라이브러리 목록
├── README.md               # 설명서
├── screenshot.jpg          # 실행 화면
├── sample_cat_studio.jpg   # 결과 예시 이미지
├── .gitignore              # .env 등 레포 제외 목록
└── .env                    # HF 토큰 (직접 만들기, 레포에 없음)
```

## 사용 기술
- Python, `streamlit`(웹 화면), `huggingface_hub`(`InferenceClient`), `python-dotenv`
- AI가 추천한 가격은 참고용이라 실제 가격과 다를 수 있습니다.
