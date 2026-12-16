import os
import io
import json
import re
import base64
import html
import time
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# 1. .env 가져오기 (이 파일과 같은 폴더의 .env)
base_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(base_dir, ".env"))
HF_TOKEN = os.getenv("HF_TOKEN")
HF_TOKEN_2 = os.getenv("HF_TOKEN_2")   # (선택) 예비 토큰 — 첫 토큰이 한도·크레딧 초과일 때 대체 수단으로 사용

# 2. 사용할 모델
LLM_MODEL = "deepseek-ai/DeepSeek-V3.2"              # 한국어 설명 → 영어 프롬프트 + 꾸미기 팁
VISION_MODEL = "Qwen/Qwen3-VL-235B-A22B-Instruct"    # 이미지를 직접 보고 가구 위치를 파악해서 수정 계획 세우기
FALLBACK_LLM_MODEL = "openai/gpt-oss-20b"           # 대체 수단: 위 모델이 한도 초과·오류일 때 쓰는 가볍고 싼 모델
EDIT_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"  # 이미지 → 이미지 (방은 그대로 두고 요청한 부분만 수정)
IMAGE_MODELS = {
    "⚡ 빠르게 (FLUX.1-schnell)": "black-forest-labs/FLUX.1-schnell",
    "💎 고화질 (FLUX.1-dev)": "black-forest-labs/FLUX.1-dev",
}

# 2-1. 토큰 절약 설정
MAX_TOKENS = 1200      # AI 답변 길이 제한 (JSON 한 개면 충분)
HISTORY_LIMIT = 3      # 대화 기록 자르기: 이전 수정 요청은 최근 3개만 보냄
IMAGE_SEND_SIZE = 768  # 비전 AI에 보내는 이미지는 768px로 줄여서 보냄

# 3. 챗봇에게 주는 지침 (system prompt) — 처음 방을 만들 때 (역할·말투·규칙·금지 사항)
SYSTEM_PROMPT = """너는 10년 경력의 친절한 인테리어 디자이너야.
말투: 친근한 존댓말(~해요체)로, 이모지는 한 번에 1개까지만 써줘.
짧게 대답해줘: 설명 글은 1~2문장으로 짧게 써줘.
사용자가 고른 방 종류, 스타일, 메인 색, 예산, 추가 요청을 보고 방 인테리어를 제안해줘.
규칙: 추천하는 물건 가격의 합계가 사용자의 예산을 넘지 않게 해줘.
규칙: 한국에서 쉽게 살 수 있는 현실적인 물건과 가격으로 추천해줘.
규칙: 추가 요청이 있으면 그림과 추천 물건에 꼭 반영해줘.
금지: 인테리어와 상관없는 이야기, 실제로 없는 브랜드·쇼핑몰 이름, 위험한 시공(전기·가스 공사) 권유는 하지 마.
"""

# 3-1. 대답 모양 (JSON) — 지침 뒤에 붙여서 보냄
OUTPUT_FORMAT = """반드시 아래 JSON 모양으로만 대답하고, JSON 밖에는 아무 글도 쓰지 마.
{
  "title": "인테리어 콘셉트 이름 (한국어, 15자 이내)",
  "concept": "콘셉트 설명 (한국어 1~2문장, 짧게)",
  "prompt_en": "이미지 생성용 영어 프롬프트 (interior design photo로 시작, 가구·조명·재질·색·구도를 자세히, photorealistic, high quality로 끝)",
  "colors": [{"name": "색 이름 (한국어)", "hex": "#RRGGBB"}],
  "items": [{"name": "추천 가구·소품 (한국어)", "price": 원 단위 숫자, "tip": "고르는 팁 한 줄"}],
  "tips": ["꾸미기 팁 한 줄"]
}
colors는 3~4개, items는 4~6개, tips는 3개로 해줘.
"""

# 4. 챗봇에게 주는 지침 — 만든 방을 추가 질문으로 고칠 때
#    이미지를 직접 보는 모델(VISION_MODEL)에게 주고, 위치만 채우게 함 → 수정 지시문은 파이썬이 조립(12번)
EDIT_PROMPT = """너는 10년 경력의 친절한 인테리어 디자이너야.
말투: 친근한 존댓말(~해요체)로, 이모지는 한 번에 1개까지만 써줘.
짧게 대답해줘: concept와 reply 같은 설명 글은 1~2문장으로 짧게 써줘.
사용자가 방 이미지를 보여 주고 고치고 싶은 점을 말해. 지금 쇼핑 리스트와 예산도 함께 줄게.
먼저 이미지를 자세히 보고, 방에 있는 가구·소품이 각각 이미지의 어디에 있는지 파악해.
위치는 항상 "이미지를 보는 사람 기준"으로 써 (the left side of the image, the right third of the image, the center of the image, in front of the window, next to the potted plant 처럼).
사용자가 말한 "오른쪽 벽", "창가", "TV 맞은편", "침대 옆" 같은 말은 이미지 안의 구체적인 자리와 그 옆에 있는 물건으로 바꿔서 써.
반드시 아래 JSON 모양으로만 대답하고, JSON 밖에는 아무 글도 쓰지 마.
{
  "action": "move(옮기기) | change(바꾸기) | add(더하기) | remove(빼기) | style(분위기·색 바꾸기) | none(인테리어와 상관없음) 중 하나의 영어 단어",
  "target": "대상 물건을 이미지에서 본 그대로 영어로 (색·재질·모양 포함, 예: the light gray fabric sofa with wooden legs)",
  "from_area": "대상이 지금 있는 자리 (영어, 이미지 기준)",
  "empty_spot": "move·remove 후 비게 되는 자리의 모습 (영어, 예: empty light oak floor in front of the window)",
  "to_area": "move·add 일 때 놓을 자리 (영어, 이미지 기준 + 옆 물건, 예: the right third of the image, against the right wall next to the potted fern)",
  "facing": "move·add 일 때 놓는 방향 (영어, 예: facing the coffee table)",
  "edit_en": "change·style 일 때만: 무엇을 어떻게 바꿀지 영어 한 문장",
  "keep": ["대상이 아닌 다른 가구·소품을 영어로, 각각 지금 위치와 함께 (예: the round wooden coffee table in the center of the image)"],
  "understood": "AI가 이해한 내용 (한국어 한 줄, 예: 왼쪽 창가의 하얀 소파 → 오른쪽 벽 화분 옆으로 이동)",
  "reply": "디자이너의 한마디 (한국어 1~2문장)",
  "items": [{"name": "가구·소품 (한국어)", "price": 원 단위 숫자, "tip": "고르는 팁 한 줄"}]
}
규칙:
- 옮기기는 물건이 하나 더 생기는 게 아니라 같은 물건이 자리를 바꾸는 거야. move 로 판단해.
- 쓰지 않는 칸은 빈 글자("")로 둬.
- items는 지금 쇼핑 리스트에서 바뀐 물건은 고치고, 새로 생긴 물건은 더하고, 없어진 물건은 빼서 전체 목록을 다시 줘. (옮기기만 했으면 그대로)
- 가격은 한국에서 살 수 있는 현실적인 가격으로 하고, 합계가 예산을 넘지 않게 해줘.
- 인테리어와 상관없는 요청이면 action은 none 으로 하고 reply에 이유를 말해줘.
- "이전 수정 요청"이 주어지면 그 흐름을 이어서 판단해줘 (예: "아까 옮긴 소파" = 이전 요청의 소파).
"""

# 4-1. 수정 지시문 틀 (테스트해 보니 '이미지 기준 위치 + 비는 자리 + 그대로 둘 물건' 을 다 적어야 잘 됨)
KEEP_TAIL = "Keep the camera angle, walls, windows, floor and lighting exactly the same. Do not add any other furniture."

# 5. 화면에서 고르는 항목
ROOMS = ["거실", "침실", "원룸 자취방", "서재·작업실", "주방", "아이 방", "드레스룸", "베란다·발코니"]
STYLES = {
    "🌿 북유럽": "Scandinavian",
    "⬜ 미니멀": "minimalist",
    "🌳 내추럴 우드": "natural wood, japandi",
    "🏙️ 모던": "modern contemporary",
    "📻 빈티지": "vintage retro",
    "🏭 인더스트리얼": "industrial loft, exposed brick and metal",
    "🏨 호텔식": "luxury hotel style",
    "🏯 한옥 감성": "modern Korean hanok style, hanji paper, wooden beams",
    "🌴 보헤미안": "bohemian, rattan, plants",
    "🎮 게이머": "gaming room, RGB LED lighting",
}
COLORS = ["화이트·베이지", "그레이", "우드 브라운", "세이지 그린", "네이비 블루", "테라코타", "파스텔 핑크", "블랙"]


# 6. LLM 대답에서 JSON 부분만 꺼내기 (```json ... ``` 으로 감싸서 줄 때도 있음)
def parse_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("AI 대답에서 JSON을 찾지 못했어요.")
    return json.loads(match.group())


# 7. 토큰 제한 대응 — 오류 종류 구분 + 대체 수단(재시도 → 예비 토큰 → 다른 모델)
NOTICES = []   # 대체 수단을 썼으면 화면에 알려 주려고 모아 둠


def error_kind(e):
    """오류를 종류별로 구분: limit(429 rate limit) / credit(402) / auth(401) / other"""
    msg = str(e).lower()
    if "429" in msg or "rate limit" in msg or "too many requests" in msg:
        return "limit"
    if "402" in msg or "payment required" in msg:
        return "credit"
    if "401" in msg or "unauthorized" in msg:
        return "auth"
    return "other"


def with_fallback(tries):
    """tries = [(설명, 함수), ...] 를 차례로 시도. 실패하면 다음 수단으로 넘어감"""
    last_error = None
    for n, (desc, fn) in enumerate(tries):
        try:
            result = fn()
            if n > 0:
                NOTICES.append(f"한도·오류 때문에 대체 수단({desc})으로 처리했어요.")
            return result
        except Exception as e:
            last_error = e
            if error_kind(e) == "limit":
                time.sleep(2)   # 429 rate limit 이면 잠깐 쉬었다가 다음 시도
    raise last_error


def ask_llm(clients, messages):
    """LLM_MODEL 로 묻고, 안 되면 예비 토큰 → FALLBACK_LLM_MODEL 순서로 대체"""
    def call(client, model):
        res = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=0.7,
        )
        return parse_json(res.choices[0].message.content)

    tries = []
    for k, client in enumerate(clients):
        key = "기본 토큰" if k == 0 else "예비 토큰"
        tries.append((f"{key} · {LLM_MODEL}", lambda c=client: call(c, LLM_MODEL)))
        tries.append((f"{key} · {FALLBACK_LLM_MODEL}", lambda c=client: call(c, FALLBACK_LLM_MODEL)))
    return with_fallback(tries)


def make_image(clients, prompt, model, image=None):
    """이미지 만들기(image 없음) / 고치기(image 있음). 실패하면 한 번 더 → 예비 토큰"""
    def call(client):
        if image is None:
            return client.text_to_image(prompt, model=model, width=1024, height=768)
        return client.image_to_image(image, prompt=prompt, model=model)

    tries = []
    for k, client in enumerate(clients):
        key = "기본 토큰" if k == 0 else "예비 토큰"
        tries.append((f"{key}", lambda c=client: call(c)))
        tries.append((f"{key} · 재시도", lambda c=client: call(c)))
    return with_fallback(tries)


# 8. 처음 인테리어 계획 받기
def make_plan(clients, room, style, color, budget, wish):
    user_msg = (
        f"방 종류: {room}\n"
        f"스타일: {style} ({STYLES[style]})\n"
        f"메인 색: {color}\n"
        f"예산: {budget:,}원\n"
        f"추가 요청: {wish or '없음'}"
    )
    system_prompt = SYSTEM_PROMPT + OUTPUT_FORMAT      # 지침(3번) + 대답 모양(3-1번)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]
    return ask_llm(clients, messages)


# 9. 추가 질문 → 이미지를 보여 주고 수정 계획 받기
def make_edit(clients, room_data, request, image):
    small = image.copy()
    small.thumbnail((IMAGE_SEND_SIZE, IMAGE_SEND_SIZE))   # 토큰 절약: 작게 줄여서 보냄
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=85)
    image_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    # 대화 기록 자르기: 지금까지의 수정 요청 중 최근 HISTORY_LIMIT 개만 보냄 (오래된 기록은 버려서 토큰 절약)
    history = [s["request"] for s in room_data["steps"] if s["request"]][-HISTORY_LIMIT:]
    user_msg = (
        f"방: {room_data['room']} / {room_data['style']} / 예산 {room_data['budget']:,}원\n"
        f"지금 쇼핑 리스트: {json.dumps(room_data['items'], ensure_ascii=False)}\n"
        f"이전 수정 요청 (최근 {HISTORY_LIMIT}개): {' / '.join(history) or '없음'}\n"
        f"고치고 싶은 점: {request}"
    )

    def call(client, with_image):
        content = [{"type": "text", "text": user_msg}]
        if with_image:
            content.insert(0, {"type": "image_url", "image_url": {"url": image_url}})
        res = client.chat.completions.create(
            model=VISION_MODEL if with_image else LLM_MODEL,
            messages=[{"role": "system", "content": EDIT_PROMPT}, {"role": "user", "content": content}],
            max_tokens=MAX_TOKENS,
            temperature=0.3,
        )
        return parse_json(res.choices[0].message.content)

    # 대체 수단: 비전 AI(기본 → 예비 토큰) → 안 되면 그림 없이 글자 LLM 으로라도 계획 세우기
    tries = [(f"{'기본' if k == 0 else '예비'} 토큰 · {VISION_MODEL}", lambda c=c: call(c, True)) for k, c in enumerate(clients)]
    tries += [(f"{'기본' if k == 0 else '예비'} 토큰 · {LLM_MODEL} (그림 없이)", lambda c=c: call(c, False)) for k, c in enumerate(clients)]
    return with_fallback(tries)


# 9-1. 수정 계획 → FLUX.1-Kontext 지시문 목록 (옮기기는 '빼기 → 놓기' 2단계, 나머지는 1단계)
def build_edit_steps(edit):
    g = lambda k: str(edit.get(k) or "").strip()
    keep = edit.get("keep") or []
    if isinstance(keep, str):
        keep = [keep]
    keep_txt = " ".join(f"{k} stays exactly where it is." for k in keep[:6])
    tail = f"{keep_txt} {KEEP_TAIL}".strip()
    action, target = g("action").lower(), g("target")

    if action == "move" and target and g("to_area"):
        return [
            f"Remove only {target} from {g('from_area') or 'its current place'}, leaving {g('empty_spot') or 'empty floor and wall'}. {tail}",
            f"Place {target} in {g('to_area')}, {g('facing') or 'facing into the room'}. Same size, color, material and style as before. There is only one of it in the room. {tail}",
        ]
    if action == "remove" and target:
        return [f"Remove only {target} from {g('from_area') or 'the room'}, leaving {g('empty_spot') or 'empty floor and wall'}. {tail}"]
    if action == "add" and target:
        return [f"Add {target} in {g('to_area') or 'a suitable empty spot'}, {g('facing') or 'facing into the room'}. {tail}".replace(" Do not add any other furniture.", "")]
    if action in ("change", "style") and g("edit_en"):
        return [f"{g('edit_en')} {tail}"]
    return []   # none 이거나 알아듣지 못함 → 이미지는 그대로


# 10. 이미지를 다운로드용 바이트로 바꾸기
def to_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


# 11. 오류를 알기 쉬운 문장으로 보여 주기
def show_error(e):
    kind = error_kind(e)
    if kind == "limit":
        st.error("요청이 너무 많아 잠시 막혔어요. (429 Rate Limit) 재시도와 대체 모델도 모두 막혔으니 1분쯤 뒤에 다시 눌러 주세요.")
    elif kind == "credit":
        st.error("허깅페이스 크레딧을 다 썼어요. (402 Payment Required) .env 에 예비 토큰 HF_TOKEN_2 를 넣거나 다음 달까지 기다려 주세요.")
    elif kind == "auth":
        st.error("토큰이 올바르지 않아요. (401) .env 의 HF_TOKEN 을 확인해 주세요.")
    else:
        st.error(f"오류가 났어요. 다시 시도해 주세요.\n\n{str(e)[:300]}")


# 12. 컬러 팔레트 · 쇼핑 리스트 · 팁 그리기
def show_details(r):
    left, right = st.columns([1, 2])
    with left:
        st.markdown("<div class='section-title'>🎨 컬러 팔레트</div>", unsafe_allow_html=True)
        for c in r["plan"].get("colors", []):
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0'>"
                f"<span style='width:28px;height:28px;border-radius:6px;background:{c['hex']};"
                f"border:1px solid #ccc;display:inline-block'></span>{c['name']} <code>{c['hex']}</code></div>",
                unsafe_allow_html=True,
            )
    with right:
        st.markdown("<div class='section-title'>🛒 추천 쇼핑 리스트" + (" (수정 반영)" if len(r["steps"]) > 1 else "") + "</div>", unsafe_allow_html=True)
        rows = [{"물건": i["name"], "예상 가격": f"{int(i['price']):,}원", "고르는 팁": i["tip"]} for i in r["items"]]
        st.dataframe(rows, hide_index=True, width="stretch")
        total = sum(int(i["price"]) for i in r["items"])
        st.markdown(f"합계 **{total:,}원** / 예산 {r['budget']:,}원")
        st.progress(min(total / r["budget"], 1.0))
        # AI가 예산을 넘겨 추천할 때가 있어서 파이썬이 직접 계산해서 알려 줌
        if total > r["budget"]:
            st.warning(f"⚠️ 예산을 {total - r['budget']:,}원 넘었어요. 아래 입력창에 **\"예산 안으로 더 저렴하게 바꿔줘\"** 라고 요청해 보세요.")

    st.markdown("<div class='section-title'>💡 꾸미기 팁</div>", unsafe_allow_html=True)
    for t in r["plan"].get("tips", []):
        st.markdown(f"- {t}")


# 13. 지금 방 하나를 화면에 그리기 (원본 → 수정 1 → 수정 2 … 를 대화처럼)
def show_room(r, room_no):
    tags = [r["room"], r["style"], r["color"], f"예산 {r['budget']:,}원", r["time"]]
    st.markdown(
        f"<div class='room-title'>🏠 {html.escape(str(r['plan']['title']))}</div>"
        f"<div class='room-tags'>{''.join(f'<span>{html.escape(t)}</span>' for t in tags)}</div>",
        unsafe_allow_html=True,
    )
    st.write(r["plan"]["concept"])

    for n, step in enumerate(r["steps"]):
        if step["request"]:
            with st.chat_message("user"):
                st.write(step["request"])
        with st.chat_message("assistant", avatar="🛋️"):
            st.markdown(f"**{step['label']}** — {step['reply']}")
            if step.get("understood"):
                st.caption(f"🧭 AI가 이해한 내용 : {step['understood']}")
            if step["image"] is not None:
                st.image(step["image"], width="stretch")
                st.download_button("📥 이미지 저장", data=step["bytes"], mime="image/jpeg",
                                   file_name=f"interior_{room_no}_{n}.jpg", key=f"dl_{room_no}_{n}")
            with st.expander("AI가 그림에 쓴 영어 프롬프트 보기"):
                st.code(step["prompt"], language=None)

    # 수정을 했으면 처음과 지금을 나란히 비교
    images = [s for s in r["steps"] if s["image"] is not None]
    if len(images) > 1:
        st.markdown("<div class='section-title'>🔍 처음 vs 지금</div>", unsafe_allow_html=True)
        a, b = st.columns(2)
        a.image(images[0]["image"], caption="처음", width="stretch")
        b.image(images[-1]["image"], caption=images[-1]["label"], width="stretch")

    show_details(r)


# 13-1. 화면 꾸미기 (따뜻한 인테리어 잡지 느낌) + 로딩 카드
#       색은 .streamlit/config.toml 과 같게 : 리넨 크림 · 오크 · 월넛 브라운 · 테라코타 · 세이지 그린
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Gowun+Batang:wght@400;700&family=Gowun+Dodum&display=swap');
:root { --linen:#FBF7F1; --oak:#F1E8DC; --oak-dark:#D9C4A8; --walnut:#3B3026; --soft:#7A6A5A;
        --terracotta:#B5653F; --sage:#7F9474; --sage-soft:#E4EADD; --card:#FFFDF9; }

html, body, .stMarkdown, p, li, label, input, textarea, button, summary { font-family:'Gowun Dodum', sans-serif; }
/* 아이콘(화살표 등)은 원래 아이콘 글꼴 그대로 */
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family:'Material Symbols Rounded' !important; }
h1, h2, h3, .hero-title, .loader-title, .section-title { font-family:'Gowun Batang', serif !important; letter-spacing:-.01em; }
.block-container { padding-top:2.2rem; max-width:1180px; }

/* 머리 — 잡지 표지처럼. 아래 띠는 원목 걸레받이 */
.hero { position:relative; padding:34px 38px 30px; margin-bottom:26px; border-radius:24px; overflow:hidden;
  background:linear-gradient(120deg,#FFFDF9 0%,#F6EEE3 55%,#EDE3D3 100%); border:1px solid var(--oak-dark); }
.hero::after { content:""; position:absolute; left:0; right:0; bottom:0; height:12px;
  background:repeating-linear-gradient(90deg,#C9A57E 0 46px,#BF9A72 46px 48px,#D2B28C 48px 98px,#BF9A72 98px 100px); }
.hero-eyebrow { font-size:13px; letter-spacing:.28em; color:var(--terracotta); font-weight:700; }
.hero-title { font-size:46px; font-weight:700; color:var(--walnut); margin:6px 0 8px; line-height:1.15; }
.hero-title span { color:var(--terracotta); }
.hero-sub { font-size:17px; color:var(--soft); max-width:56ch; margin:0; }
.hero-lamp { position:absolute; right:42px; top:18px; font-size:74px; filter:drop-shadow(0 10px 14px rgba(59,48,38,.18)); }
.hero-steps { display:flex; flex-wrap:wrap; gap:10px; margin-top:18px; }
.hero-steps div { padding:7px 14px; border-radius:999px; background:var(--card); border:1px solid var(--oak-dark); font-size:14px; color:var(--walnut); }
.hero-steps b { color:var(--terracotta); margin-right:4px; }

/* 사이드바 — 자재 견본판 */
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#F1E8DC,#EADCC9); border-right:1px solid var(--oak-dark); }
section[data-testid="stSidebar"] h2 { font-family:'Gowun Batang', serif !important; color:var(--walnut); }
section[data-testid="stSidebar"] label p { font-weight:700; color:var(--walnut); }

/* 버튼 */
.stButton > button, .stDownloadButton > button { border-radius:14px; font-weight:700; transition:transform .15s, box-shadow .15s; }
.stButton > button[kind="primary"] { background:linear-gradient(135deg,#C2714A,#A85A36); border:none; box-shadow:0 6px 16px rgba(181,101,63,.3); }
.stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-2px); }

/* 사진은 액자처럼 */
[data-testid="stImage"] img { border-radius:16px; box-shadow:0 14px 30px rgba(59,48,38,.16); border:6px solid #FFFDF9; }

/* 대화 말풍선 · 표 · 입력창 */
[data-testid="stChatMessage"] { background:var(--card); border:1px solid var(--oak); border-radius:18px; padding:14px 16px; }
[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; border:1px solid var(--oak); }
[data-testid="stChatInput"] textarea { font-size:15px; }
.room-title { font-family:'Gowun Batang', serif; font-size:32px; font-weight:700; color:var(--walnut); margin:6px 0 2px; }
.room-tags { display:flex; flex-wrap:wrap; gap:6px; margin:6px 0 10px; }
.room-tags span { padding:3px 11px; border-radius:999px; background:var(--sage-soft); color:#4E6145; font-size:13px; }
.section-title { font-size:20px; font-weight:700; color:var(--walnut); margin:18px 0 8px; }

/* 처음 화면 안내 카드 */
.empty { padding:38px; border-radius:22px; text-align:center; background:var(--card); border:2px dashed var(--oak-dark); }
.empty .big { font-size:64px; }
.empty h3 { margin:6px 0; color:var(--walnut); }
.empty p { color:var(--soft); }
.ideas { display:flex; justify-content:center; flex-wrap:wrap; gap:10px; margin-top:14px; }
.ideas div { padding:10px 16px; border-radius:14px; background:var(--oak); font-size:14px; }

/* 로딩 카드 — 점이 차례로 통통 튐 */
.loader-card { display:flex; align-items:center; gap:18px; margin:12px 0 20px; padding:22px 26px; border-radius:20px;
  background:linear-gradient(135deg,#FFFDF9,#F4EBDF); border:1px solid var(--oak-dark); box-shadow:0 10px 24px rgba(59,48,38,.08); }
.loader-emoji { font-size:44px; animation:bob 1.6s ease-in-out infinite; }
.loader-title { font-size:23px; font-weight:700; color:var(--walnut); }
.loader-sub { margin-top:4px; font-size:15px; color:var(--soft); }
.dots span { display:inline-block; margin-left:2px; color:var(--terracotta); animation:jump 1.2s ease-in-out infinite; }
.dots span:nth-child(2) { animation-delay:.15s; }
.dots span:nth-child(3) { animation-delay:.3s; }
.loader-bar { height:7px; margin-top:12px; border-radius:7px; background:var(--oak); overflow:hidden; }
.loader-bar div { height:100%; border-radius:7px; background:linear-gradient(90deg,var(--sage),var(--terracotta)); transition:width .4s; }
@keyframes jump { 0%,60%,100% { transform:translateY(0); } 30% { transform:translateY(-10px); } }
@keyframes bob { 0%,100% { transform:translateY(0) rotate(0deg); } 50% { transform:translateY(-6px) rotate(-4deg); } }
@media (max-width: 700px) { .hero-title { font-size:34px; } .hero-lamp { display:none; } }
</style>
"""

HERO_HTML = """
<div class="hero">
  <div class="hero-lamp">🛋️</div>
  <div class="hero-eyebrow">AI INTERIOR IMAGINE</div>
  <div class="hero-title">방 인테리어 <span>상상</span></div>
  <p class="hero-sub">방 종류와 스타일만 고르면 AI 디자이너가 상상도를 그리고, 색 조합·쇼핑 리스트·꾸미기 팁까지 챙겨 드려요. 마음에 안 드는 곳은 말로 고쳐 보세요.</p>
  <div class="hero-steps">
    <div><b>①</b>왼쪽에서 내 방 고르기</div>
    <div><b>②</b>AI가 상상도 그리기</div>
    <div><b>③</b>"소파를 오른쪽 벽으로 옮겨줘" 처럼 말로 고치기</div>
  </div>
</div>
"""

EMPTY_HTML = """
<div class="empty">
  <div class="big">🌿</div>
  <h3>아직 상상한 방이 없어요</h3>
  <p>왼쪽 <b>내 방 설정</b>에서 방을 고르고 <b>✨ 새 방 상상하기</b>를 눌러 보세요.</p>
  <div class="ideas">
    <div>🌿 북유럽 · 원룸 자취방 · "고양이를 키워요"</div>
    <div>🏯 한옥 감성 · 침실 · "창문이 커요"</div>
    <div>🎮 게이머 · 서재·작업실 · "모니터가 2대예요"</div>
  </div>
</div>
"""


def show_loading(placeholder, title, sub, done, total, emoji="🛋️"):
    """placeholder 자리에 로딩 카드 그리기. done/total 로 아래 막대가 차오름"""
    pct = int(done / total * 100)
    placeholder.markdown(
        f"<div class='loader-card'><div class='loader-emoji'>{emoji}</div><div style='flex:1'>"
        f"<div class='loader-title'>{title}<span class='dots'><span>.</span><span>.</span><span>.</span></span></div>"
        f"<div class='loader-sub'>{sub}</div>"
        f"<div class='loader-bar'><div style='width:{pct}%'></div></div></div></div>",
        unsafe_allow_html=True,
    )


# 14. 화면 구성
st.set_page_config(page_title="방 인테리어 상상", page_icon="🛋️", layout="wide")
st.markdown(THEME_CSS, unsafe_allow_html=True)
st.markdown(HERO_HTML, unsafe_allow_html=True)

if not HF_TOKEN:
    st.error("HF_TOKEN이 없어요. 이 폴더에 .env 파일을 만들고 `HF_TOKEN=hf_...` 를 넣어 주세요.")
    st.stop()

if "rooms" not in st.session_state:
    st.session_state.rooms = []   # 지금까지 만든 방 (최신이 앞)

# 지난번에 대체 수단을 썼으면 한 번 알려 주기
for note in st.session_state.pop("notices", []):
    st.info(f"🔁 {note}")

# 서버가 오래 응답이 없으면 끝없이 기다리지 않도록 timeout(초) 지정
# 토큰마다 클라이언트를 만들어 둠 (예비 토큰이 있으면 대체 수단으로 사용)
tokens = [t for t in (HF_TOKEN, HF_TOKEN_2) if t]
llm_clients = [InferenceClient(provider="auto", api_key=t, timeout=90) for t in tokens]
image_clients = [InferenceClient(provider="fal-ai", api_key=t, timeout=120) for t in tokens]

with st.sidebar:
    st.header("🏡 내 방 설정")
    st.caption("자재 견본을 고르듯 하나씩 골라 주세요")
    room = st.selectbox("방 종류", ROOMS)
    style = st.radio("스타일", list(STYLES.keys()))
    color = st.selectbox("메인 색", COLORS)
    budget = st.slider("소품·가구 예산 (원)", 100_000, 5_000_000, 1_000_000, step=100_000, format="%d")
    wish = st.text_area("추가 요청 (선택)", placeholder="예: 고양이를 키워요 / 창문이 작아요 / 책이 많아요")
    quality = st.radio("그림 품질", list(IMAGE_MODELS.keys()))
    go = st.button("✨ 새 방 상상하기", type="primary", width="stretch")

# 15. 새 방 만들기 (결과가 나올 자리에 로딩 카드)
if go:
    loader = st.empty()
    try:
        show_loading(loader, "꾸며진 내 방 상상하는 중", "📝 AI 디자이너가 인테리어 계획을 세우고 있어요 (1/2)", 0.3, 2)
        plan = make_plan(llm_clients, room, style, color, budget, wish)
        show_loading(loader, "꾸며진 내 방 상상하는 중", f"🎨 「{html.escape(str(plan.get('title', '')))}」 상상도를 그리고 있어요 (2/2)", 1.3, 2, emoji="🎨")
        image = make_image(image_clients, plan["prompt_en"], IMAGE_MODELS[quality])
        loader.empty()
        for note in NOTICES:
            st.info(f"🔁 {note}")
        st.session_state.rooms.insert(0, {
            "room": room, "style": style, "color": color, "budget": budget,
            "time": datetime.now().strftime("%H:%M:%S"),
            "plan": plan, "items": plan.get("items", []),
            "steps": [{"label": "처음 상상도", "request": "", "reply": "요청하신 방을 그려 봤어요!",
                       "prompt": plan["prompt_en"], "image": image, "bytes": to_bytes(image)}],
        })
    except Exception as e:
        loader.empty()
        show_error(e)

rooms = st.session_state.rooms
request = None
if rooms:
    request = st.chat_input("이 방에서 바꾸고 싶은 점을 적어 주세요 (예: 하얀 소파를 오른쪽 벽으로 옮겨줘 / 소파를 남색으로 바꿔줘 / 창가에 화분을 놓아줘)")

if not rooms:
    st.markdown(EMPTY_HTML, unsafe_allow_html=True)
else:
    show_room(rooms[0], len(rooms))

    # 16. 추가 질문으로 지금 방 고치기 — 지금 방 아래에 내 질문 + 로딩 카드를 띄우고, 끝나면 화면을 다시 그림
    if request:
        r = rooms[0]
        with st.chat_message("user"):
            st.write(request)
        loader = st.empty()
        try:
            last = [s for s in r["steps"] if s["image"] is not None][-1]["image"]
            show_loading(loader, "요청대로 내 방 고치는 중", "👀 AI가 지금 방을 보고 가구 위치를 파악하고 있어요", 0.3, 3, emoji="👀")
            edit = make_edit(llm_clients, r, request, last)
            prompts = build_edit_steps(edit)
            step = {"label": f"수정 {len(r['steps'])}", "request": request, "reply": edit.get("reply", ""),
                    "understood": edit.get("understood", ""), "prompt": "\n\n".join(prompts),
                    "image": None, "bytes": None}
            for i, p in enumerate(prompts):
                what = ["원래 자리에서 빼는 중", "새 자리에 놓는 중"][i] if len(prompts) == 2 else "그림을 고치는 중"
                sub = f"🧭 {html.escape(step['understood'])}<br>🎨 {what} ({i + 1}/{len(prompts)})"
                show_loading(loader, "요청대로 내 방 고치는 중", sub, 1 + i * 2 / len(prompts), 3, emoji="🎨")
                last = make_image(image_clients, p, EDIT_MODEL, image=last)
            if prompts:
                step["image"], step["bytes"] = last, to_bytes(last)
                if isinstance(edit.get("items"), list) and edit["items"]:
                    r["items"] = edit["items"]
            r["steps"].append(step)
            st.session_state.notices = list(NOTICES)   # 다시 그린 뒤에도 보이도록 저장
            finished = True
        except Exception as e:
            finished = False
            show_error(e)
        loader.empty()
        if finished:
            st.rerun()   # 새 수정 결과를 대화 순서대로 다시 그리기 (try 밖에서 호출)

    if len(rooms) > 1:
        st.divider()
        st.subheader(f"🖼️ 내 상상 갤러리 ({len(rooms)}개)")
        cols = st.columns(3)
        for i, r in enumerate(rooms[1:]):
            last = [s for s in r["steps"] if s["image"] is not None][-1]
            with cols[i % 3]:
                st.image(last["image"], caption=f"{r['plan']['title']} · {r['style']} · {last['label']}", width="stretch")
