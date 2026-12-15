
import os
import json
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(page_title="المستشار العقاري الذكي - مصر", page_icon="🏠", layout="wide")

# القائمة الجانبية (Sidebar) زي الصورة بالظبط
with st.sidebar:
    st.title("🏠 SEDA Real Estate AI")
    st.markdown("**مشروع التخرج - مبادرة رواد مصر الرقمية (DEPI)**")
    st.divider()
    st.markdown("• **Data Engine:** Cleaned Egyptian Real Estate Dataset")
    st.markdown("• **Pricing Benchmark:** Median Price/Sqm & Fair Range")
    st.markdown("• **AI Advisor:** Gemini Egyptian Arabic Assistant")
    st.divider()
    if st.button("🗑️ مسح المحادثة"):
        st.session_state.messages = []
        st.rerun()

# تحميل البيانات وتنظيفها (مع التخزين المؤقت للسرعة)
@st.cache_data
def load_clean_data():
    df = pd.read_csv('ملف المشروع.csv')
    df['Price'] = pd.to_numeric(df['Price'].astype(str).str.replace(',', '', regex=False), errors='coerce')
    df['Area'] = pd.to_numeric(df['Area'].astype(str).str.replace(',', '', regex=False), errors='coerce')
    df = df.dropna(subset=['Price', 'Area', 'City', 'Type'])
    df = df[(df['Price'] >= 200000) & (df['Area'] >= 25)].copy()
    df['Price_Per_Sqm'] = df['Price'] / df['Area']
    df = df[(df['Price_Per_Sqm'] >= 3500) & (df['Price_Per_Sqm'] <= 120000)].reset_index(drop=True)
    return df

df = load_clean_data()

def build_market_summary(user_text):
    # استخراج ملخص لأشهر المناطق من الداتا عشان البوت يجاوب على أي ميزانية أو منطقة بالأرقام الحقيقية
    top_cities = df.groupby('City').agg(
        listings=('Price', 'count'),
        median_pps=('Price_Per_Sqm', 'median'),
        median_price=('Price', 'median')
    ).sort_values('listings', ascending=False).head(15).round(0).to_dict(orient='index')
    return json.dumps(top_cities, ensure_ascii=False)

client = genai.Client()

SYSTEM_INSTRUCTION = """
أنت المستشار العقاري الذكي لمشروع SEDA في السوق المصري، تتحدث بالعامية المصرية بأسلوب ودود واحترافي (مثل: يا أهلاً بيك يا فندم / يا باشا، منور!).
مهمتك مساعدة المشتري أو المستثمر سواء سأل عن ميزانية استثمارية أو تقييم سعر عقار معين بناءً على بيانات السوق الحقيقية المرفقة لك.
قواعد مهمة:
1. لا تخترع أرقاماً من عندك؛ اعتمد على إحصائيات السوق المرفقة في الرسالة.
2. نظّم ردك في نقاط واضحة (ترشيحات المناطق/الكمبوندات أو تقييم السعر العادل للمتر)، واختم بنصيحة عقارية عملية.
"""

st.subheader("🤖 المستشار العقاري الذكي - SEDA")

if "messages" not in st.session_state:
    st.session_state.messages = []

# عرض المحادثات السابقة
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(f"<div dir='rtl' style='text-align: right;'>{msg['content']}</div>", unsafe_allow_html=True)

# خانة كتابة الرسالة تحت زي ChatGPT
if prompt := st.chat_input("اكتب سؤالك هنا... مثلاً: معايا 4000000 جنيه إيه اقتراحك ليا للاستثمار؟"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(f"<div dir='rtl' style='text-align: right;'>{prompt}</div>", unsafe_allow_html=True)

    with st.chat_message("assistant"):
        with st.spinner("جاري تحليل السوق العقاري..."):
            market_context = build_market_summary(prompt)
            full_prompt = f"إحصائيات السوق المصري لأبرز المناطق (وسيط سعر المتر ووسيط السعر بالجنيه):\n{market_context}\n\nسؤال المستخدم: {prompt}"
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=full_prompt,
                config={"system_instruction": SYSTEM_INSTRUCTION, "temperature": 0.4}
            )
            reply = response.text
            st.markdown(f"<div dir='rtl' style='text-align: right;'>{reply}</div>", unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": reply})
