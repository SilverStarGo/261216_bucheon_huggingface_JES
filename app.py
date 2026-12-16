import os
import io
import json
import re
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# 1. .env 가져오기 (이 파일과 같은 폴더의 .env)
base_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(base_dir, ".env"))
HF_TOKEN = os.getenv("HF_TOKEN")

# 2. 사용할 모델
LLM_MODEL = "deepseek-ai/DeepSeek-V3.2"              # 한국어 설명 → 영어 프롬프트 + 꾸미기 팁
EDIT_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"  # 이미지 → 이미지 (방은 그대로 두고 요청한 부분만 수정)
IMAGE_MODELS = {
    "⚡ 빠르게 (FLUX.1-schnell)": "black-forest-labs/FLUX.1-schnell",
    "💎 고화질 (FLUX.1-dev)": "black-forest-labs/FLUX.1-dev",
}

# 3. 챗봇에게 주는 지침 (system prompt) — 처음 방을 만들 때
SYSTEM_PROMPT = """너는 10년 경력의 친절한 인테리어 디자이너야.
사용자가 고른 방 종류, 스타일, 메인 색, 예산, 추가 요청을 보고 방 인테리어를 제안해줘.
반드시 아래 JSON 모양으로만 대답하고, JSON 밖에는 아무 글도 쓰지 마.
{
  "title": "인테리어 콘셉트 이름 (한국어, 15자 이내)",
  "concept": "콘셉트 설명 (한국어 2문장)",
  "prompt_en": "이미지 생성용 영어 프롬프트 (interior design photo로 시작, 가구·조명·재질·색·구도를 자세히, photorealistic, high quality로 끝)",
  "colors": [{"name": "색 이름 (한국어)", "hex": "#RRGGBB"}],
  "items": [{"name": "추천 가구·소품 (한국어)", "price": 원 단위 숫자, "tip": "고르는 팁 한 줄"}],
  "tips": ["꾸미기 팁 한 줄"]
}
규칙:
- colors는 3~4개, items는 4~6개, tips는 3개.
- items의 price 합계가 사용자의 예산을 넘지 않게 해줘.
- 한국에서 쉽게 살 수 있는 현실적인 물건과 가격으로 추천해줘.
- 추가 요청이 있으면 prompt_en과 items에 꼭 반영해줘.
"""

# 4. 챗봇에게 주는 지침 — 만든 방을 추가 질문으로 고칠 때
EDIT_PROMPT = """너는 10년 경력의 친절한 인테리어 디자이너야.
사용자가 이미 만든 방 이미지를 보고 고치고 싶은 점을 말해. 지금 쇼핑 리스트와 예산도 함께 줄게.
반드시 아래 JSON 모양으로만 대답하고, JSON 밖에는 아무 글도 쓰지 마.
{
  "edit_en": "이미지 수정용 영어 지시문 (바꿀 부분만 구체적으로, 마지막은 Keep everything else in the room exactly the same.)",
  "reply": "디자이너의 한마디 (한국어 1~2문장, 무엇을 어떻게 바꿨는지)",
  "items": [{"name": "가구·소품 (한국어)", "price": 원 단위 숫자, "tip": "고르는 팁 한 줄"}]
}
규칙:
- items는 지금 쇼핑 리스트에서 바뀐 물건은 고치고, 새로 생긴 물건은 더하고, 없어진 물건은 빼서 전체 목록을 다시 줘.
- 가격은 한국에서 살 수 있는 현실적인 가격으로 해줘.
- items의 price 합계가 예산을 넘지 않게 해줘. 넘으면 덜 중요한 물건을 빼거나 더 싼 물건으로 바꿔줘.
- 인테리어와 상관없는 요청이면 edit_en은 빈 글자("")로 두고 reply에 이유를 말해줘.
"""

# 5. 화면에서 고르는 항목
ROOMS = ["거실", "침실", "원룸 자취방", "서재·작업실", "주방", "아이 방", "드레스룸", "베란다·발코니"]
STYLES = {
    "🌿 북유럽": "Scandinavian",
    "⬜ 미니멀": "minimalist",
    "🪵 내추럴 우드": "natural wood, japandi",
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


# 7. LLM에게 묻고 JSON으로 받기
def ask_llm(client, system, user_msg):
    res = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
        max_tokens=1500,
        temperature=0.7,
    )
    return parse_json(res.choices[0].message.content)


# 8. 처음 인테리어 계획 받기
def make_plan(client, room, style, color, budget, wish):
    user_msg = (
        f"방 종류: {room}\n"
        f"스타일: {style} ({STYLES[style]})\n"
        f"메인 색: {color}\n"
        f"예산: {budget:,}원\n"
        f"추가 요청: {wish or '없음'}"
    )
    return ask_llm(client, SYSTEM_PROMPT, user_msg)


# 9. 추가 질문 → 수정 계획 받기
def make_edit(client, room_data, request):
    user_msg = (
        f"방: {room_data['room']} / {room_data['style']} / 예산 {room_data['budget']:,}원\n"
        f"지금 쇼핑 리스트: {json.dumps(room_data['items'], ensure_ascii=False)}\n"
        f"고치고 싶은 점: {request}"
    )
    return ask_llm(client, EDIT_PROMPT, user_msg)


# 10. 이미지를 다운로드용 바이트로 바꾸기
def to_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


# 11. 오류를 알기 쉬운 문장으로 보여 주기
def show_error(e):
    msg = str(e)
    if "402" in msg:
        st.error("허깅페이스 무료 크레딧을 다 썼어요. (402 Payment Required) 다른 토큰을 쓰거나 다음 달까지 기다려 주세요.")
    elif "401" in msg:
        st.error("토큰이 올바르지 않아요. (401) .env 의 HF_TOKEN 을 확인해 주세요.")
    else:
        st.error(f"오류가 났어요. 다시 시도해 주세요.\n\n{msg[:300]}")


# 12. 컬러 팔레트 · 쇼핑 리스트 · 팁 그리기
def show_details(r):
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**🎨 컬러 팔레트**")
        for c in r["plan"].get("colors", []):
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0'>"
                f"<span style='width:28px;height:28px;border-radius:6px;background:{c['hex']};"
                f"border:1px solid #ccc;display:inline-block'></span>{c['name']} <code>{c['hex']}</code></div>",
                unsafe_allow_html=True,
            )
    with right:
        st.markdown("**🛒 추천 쇼핑 리스트**" + (" (수정 반영)" if len(r["steps"]) > 1 else ""))
        rows = [{"물건": i["name"], "예상 가격": f"{int(i['price']):,}원", "고르는 팁": i["tip"]} for i in r["items"]]
        st.dataframe(rows, hide_index=True, width="stretch")
        total = sum(int(i["price"]) for i in r["items"])
        st.markdown(f"합계 **{total:,}원** / 예산 {r['budget']:,}원")
        st.progress(min(total / r["budget"], 1.0))
        # AI가 예산을 넘겨 추천할 때가 있어서 파이썬이 직접 계산해서 알려 줌
        if total > r["budget"]:
            st.warning(f"⚠️ 예산을 {total - r['budget']:,}원 넘었어요. 아래 입력창에 **\"예산 안으로 더 저렴하게 바꿔줘\"** 라고 요청해 보세요.")

    st.markdown("**💡 꾸미기 팁**")
    for t in r["plan"].get("tips", []):
        st.markdown(f"- {t}")


# 13. 지금 방 하나를 화면에 그리기 (원본 → 수정 1 → 수정 2 … 를 대화처럼)
def show_room(r, room_no):
    st.subheader(f"🏠 {r['plan']['title']}")
    st.caption(f"{r['room']} · {r['style']} · {r['color']} · 예산 {r['budget']:,}원 · {r['time']}")
    st.write(r["plan"]["concept"])

    for n, step in enumerate(r["steps"]):
        if step["request"]:
            with st.chat_message("user"):
                st.write(step["request"])
        with st.chat_message("assistant", avatar="🛋️"):
            st.markdown(f"**{step['label']}** — {step['reply']}")
            if step["image"] is not None:
                st.image(step["image"], width="stretch")
                st.download_button("📥 이미지 저장", data=step["bytes"], mime="image/jpeg",
                                   file_name=f"interior_{room_no}_{n}.jpg", key=f"dl_{room_no}_{n}")
            with st.expander("AI가 그림에 쓴 영어 프롬프트 보기"):
                st.code(step["prompt"], language=None)

    # 수정을 했으면 처음과 지금을 나란히 비교
    images = [s for s in r["steps"] if s["image"] is not None]
    if len(images) > 1:
        st.markdown("**🔍 처음 vs 지금**")
        a, b = st.columns(2)
        a.image(images[0]["image"], caption="처음", width="stretch")
        b.image(images[-1]["image"], caption=images[-1]["label"], width="stretch")

    show_details(r)


# 14. 화면 구성
st.set_page_config(page_title="방 인테리어 상상", page_icon="🛋️", layout="wide")
st.title("🛋️ 방 인테리어 상상")
st.write("방 종류와 스타일을 고르면 AI가 **인테리어 상상도**를 그리고, **색 조합·쇼핑 리스트·꾸미기 팁**까지 알려줘요. "
         "결과가 나오면 아래 입력창에 **\"소파를 남색으로 바꿔줘\"** 처럼 적어서 그 방을 계속 고칠 수 있어요.")

if not HF_TOKEN:
    st.error("HF_TOKEN이 없어요. 이 폴더에 .env 파일을 만들고 `HF_TOKEN=hf_...` 를 넣어 주세요.")
    st.stop()

if "rooms" not in st.session_state:
    st.session_state.rooms = []   # 지금까지 만든 방 (최신이 앞)

llm_client = InferenceClient(provider="auto", api_key=HF_TOKEN)
image_client = InferenceClient(provider="fal-ai", api_key=HF_TOKEN)

with st.sidebar:
    st.header("🧩 내 방 설정")
    room = st.selectbox("방 종류", ROOMS)
    style = st.radio("스타일", list(STYLES.keys()))
    color = st.selectbox("메인 색", COLORS)
    budget = st.slider("소품·가구 예산 (원)", 100_000, 5_000_000, 1_000_000, step=100_000, format="%d")
    wish = st.text_area("추가 요청 (선택)", placeholder="예: 고양이를 키워요 / 창문이 작아요 / 책이 많아요")
    quality = st.radio("그림 품질", list(IMAGE_MODELS.keys()))
    go = st.button("✨ 새 방 상상하기", type="primary", width="stretch")

# 15. 새 방 만들기
if go:
    try:
        with st.status("AI 디자이너가 작업 중이에요...", expanded=True) as status:
            st.write("📝 인테리어 계획 세우는 중...")
            plan = make_plan(llm_client, room, style, color, budget, wish)
            st.write("🎨 상상도 그리는 중...")
            image = image_client.text_to_image(plan["prompt_en"], model=IMAGE_MODELS[quality], width=1024, height=768)
            status.update(label="완성!", state="complete", expanded=False)
        st.session_state.rooms.insert(0, {
            "room": room, "style": style, "color": color, "budget": budget,
            "time": datetime.now().strftime("%H:%M:%S"),
            "plan": plan, "items": plan.get("items", []),
            "steps": [{"label": "처음 상상도", "request": "", "reply": "요청하신 방을 그려 봤어요!",
                       "prompt": plan["prompt_en"], "image": image, "bytes": to_bytes(image)}],
        })
    except Exception as e:
        show_error(e)

rooms = st.session_state.rooms

# 16. 추가 질문으로 지금 방 고치기 (가장 최근 이미지를 FLUX.1-Kontext 로 수정)
if rooms:
    request = st.chat_input("이 방에서 바꾸고 싶은 점을 적어 주세요 (예: 소파를 남색으로 바꿔줘 / 벽에 액자를 걸어줘)")
    if request:
        r = rooms[0]
        try:
            with st.status("요청대로 방을 고치는 중이에요...", expanded=True) as status:
                st.write("📝 수정 계획 세우는 중...")
                edit = make_edit(llm_client, r, request)
                n_edit = len(r["steps"])
                step = {"label": f"수정 {n_edit}", "request": request, "reply": edit.get("reply", ""),
                        "prompt": edit.get("edit_en", ""), "image": None, "bytes": None}
                if step["prompt"]:
                    st.write("🎨 이미지 고치는 중...")
                    last = [s for s in r["steps"] if s["image"] is not None][-1]["image"]
                    new_image = image_client.image_to_image(last, prompt=step["prompt"], model=EDIT_MODEL)
                    step["image"], step["bytes"] = new_image, to_bytes(new_image)
                    r["items"] = edit.get("items", r["items"])
                status.update(label="수정 완료!", state="complete", expanded=False)
            r["steps"].append(step)
        except Exception as e:
            show_error(e)

if not rooms:
    st.info("👈 왼쪽에서 방을 설정하고 **✨ 새 방 상상하기**를 눌러 보세요.")
else:
    show_room(rooms[0], len(rooms))
    if len(rooms) > 1:
        st.divider()
        st.subheader(f"🖼️ 내 상상 갤러리 ({len(rooms)}개)")
        cols = st.columns(3)
        for i, r in enumerate(rooms[1:]):
            last = [s for s in r["steps"] if s["image"] is not None][-1]
            with cols[i % 3]:
                st.image(last["image"], caption=f"{r['plan']['title']} · {r['style']} · {last['label']}", width="stretch")
