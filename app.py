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
LLM_MODEL = "deepseek-ai/DeepSeek-V3.2"          # 한국어 설명 → 영어 프롬프트 + 꾸미기 팁
IMAGE_MODELS = {
    "⚡ 빠르게 (FLUX.1-schnell)": "black-forest-labs/FLUX.1-schnell",
    "💎 고화질 (FLUX.1-dev)": "black-forest-labs/FLUX.1-dev",
}

# 3. 챗봇에게 주는 지침 (system prompt)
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

# 4. 화면에서 고르는 항목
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


# 5. LLM 대답에서 JSON 부분만 꺼내기 (```json ... ``` 으로 감싸서 줄 때도 있음)
def parse_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("AI 대답에서 JSON을 찾지 못했어요.")
    return json.loads(match.group())


# 6. LLM에게 인테리어 계획 받기
def make_plan(client, room, style, color, budget, wish):
    user_msg = (
        f"방 종류: {room}\n"
        f"스타일: {style} ({STYLES[style]})\n"
        f"메인 색: {color}\n"
        f"예산: {budget:,}원\n"
        f"추가 요청: {wish or '없음'}"
    )
    res = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=1500,
        temperature=0.8,
    )
    return parse_json(res.choices[0].message.content)


# 7. 영어 프롬프트로 이미지 만들기 (PIL.Image 로 돌려줌)
def make_image(client, prompt, model):
    return client.text_to_image(prompt, model=model, width=1024, height=768)


# 8. 이미지를 다운로드용 바이트로 바꾸기
def to_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


# 9. 결과 한 개를 화면에 그리기
def show_result(r, key):
    st.subheader(f"🏠 {r['plan']['title']}")
    st.caption(f"{r['room']} · {r['style']} · {r['color']} · 예산 {r['budget']:,}원 · {r['time']}")
    st.image(r["image"], width="stretch")
    st.write(r["plan"]["concept"])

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
        st.markdown("**🛒 추천 쇼핑 리스트**")
        items = r["plan"].get("items", [])
        rows = [{"물건": i["name"], "예상 가격": f"{int(i['price']):,}원", "고르는 팁": i["tip"]} for i in items]
        st.dataframe(rows, hide_index=True, width="stretch")
        total = sum(int(i["price"]) for i in items)
        st.markdown(f"합계 **{total:,}원** / 예산 {r['budget']:,}원")
        st.progress(min(total / r["budget"], 1.0))

    st.markdown("**💡 꾸미기 팁**")
    for t in r["plan"].get("tips", []):
        st.markdown(f"- {t}")

    with st.expander("AI가 그림에 쓴 영어 프롬프트 보기"):
        st.code(r["plan"]["prompt_en"], language=None)

    st.download_button("📥 이미지 저장", data=r["bytes"], file_name=f"interior_{key}.jpg", mime="image/jpeg", key=f"dl_{key}")


# 10. 화면 구성
st.set_page_config(page_title="방 인테리어 상상", page_icon="🛋️", layout="wide")
st.title("🛋️ 방 인테리어 상상")
st.write("방 종류와 스타일을 고르면 AI가 **인테리어 상상도**를 그리고, **색 조합·쇼핑 리스트·꾸미기 팁**까지 알려줘요.")

if not HF_TOKEN:
    st.error("HF_TOKEN이 없어요. 이 폴더에 .env 파일을 만들고 `HF_TOKEN=hf_...` 를 넣어 주세요.")
    st.stop()

if "gallery" not in st.session_state:
    st.session_state.gallery = []   # 지금까지 만든 결과 (최신이 앞)

with st.sidebar:
    st.header("🧩 내 방 설정")
    room = st.selectbox("방 종류", ROOMS)
    style = st.radio("스타일", list(STYLES.keys()))
    color = st.selectbox("메인 색", COLORS)
    budget = st.slider("소품·가구 예산 (원)", 100_000, 5_000_000, 1_000_000, step=100_000, format="%d")
    wish = st.text_area("추가 요청 (선택)", placeholder="예: 고양이를 키워요 / 창문이 작아요 / 책이 많아요")
    quality = st.radio("그림 품질", list(IMAGE_MODELS.keys()))
    go = st.button("✨ 인테리어 상상하기", type="primary", width="stretch")

if go:
    client = InferenceClient(provider="auto", api_key=HF_TOKEN)
    image_client = InferenceClient(provider="fal-ai", api_key=HF_TOKEN)
    try:
        with st.status("AI 디자이너가 작업 중이에요...", expanded=True) as status:
            st.write("📝 인테리어 계획 세우는 중...")
            plan = make_plan(client, room, style, color, budget, wish)
            st.write("🎨 상상도 그리는 중...")
            image = make_image(image_client, plan["prompt_en"], IMAGE_MODELS[quality])
            status.update(label="완성!", state="complete", expanded=False)
        st.session_state.gallery.insert(0, {
            "room": room, "style": style, "color": color, "budget": budget,
            "time": datetime.now().strftime("%H:%M:%S"),
            "plan": plan, "image": image, "bytes": to_bytes(image),
        })
    except Exception as e:
        msg = str(e)
        if "402" in msg:
            st.error("허깅페이스 무료 크레딧을 다 썼어요. (402 Payment Required) 다른 토큰을 쓰거나 다음 달까지 기다려 주세요.")
        elif "401" in msg:
            st.error("토큰이 올바르지 않아요. (401) .env 의 HF_TOKEN 을 확인해 주세요.")
        else:
            st.error(f"오류가 났어요. 다시 눌러 주세요.\n\n{msg[:300]}")

gallery = st.session_state.gallery
if not gallery:
    st.info("👈 왼쪽에서 방을 설정하고 **✨ 인테리어 상상하기**를 눌러 보세요.")
else:
    show_result(gallery[0], len(gallery))
    if len(gallery) > 1:
        st.divider()
        st.subheader(f"🖼️ 내 상상 갤러리 ({len(gallery)}개)")
        cols = st.columns(3)
        for i, r in enumerate(gallery[1:]):
            with cols[i % 3]:
                st.image(r["image"], caption=f"{r['plan']['title']} · {r['style']}", width="stretch")
