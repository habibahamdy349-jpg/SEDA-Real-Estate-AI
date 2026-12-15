import json
import os
from google import genai
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(
    page_title="منصة التسعير والترشيحات والاستشارات العقارية الذكية EG",
    page_icon="🏠",
    layout="wide",
)

# --- Custom CSS for Better UI & RTL Support ---
st.markdown(
    """
    <style>
    .stMetric {
        background-color: rgba(28, 131, 225, 0.08);
        border: 1px solid rgba(28, 131, 225, 0.25);
        padding: 14px 18px;
        border-radius: 12px;
    }
    .rec-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
        direction: rtl;
        text-align: right;
    }
    .rec-card h4 {
        margin: 0 0 8px 0;
        color: #38bdf8;
        font-size: 1.1rem;
    }
    .rec-card p {
        margin: 4px 0;
        font-size: 0.95rem;
        color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
  st.title("🏠 SEDA Real Estate AI")
  st.markdown("**مشروع التخرج - مبادرة رواد مصر الرقمية (DEPI)**")
  st.divider()
  st.markdown("• **Pricing Engine:** Random Forest + Market PPS")
  st.markdown("• **Smart Recommender:** Budget & Unit Filter")
  st.markdown("• **AI Advisor:** Egyptian Arabic Assistant")
  st.divider()
  if st.button("🗑️ مسح سجل الشات", width="stretch"):
    st.session_state.messages = []
    st.rerun()


def find_col(df, candidates):
  lower_map = {c.lower().strip(): c for c in df.columns}
  for cand in candidates:
    if cand.lower().strip() in lower_map:
      return lower_map[cand.lower().strip()]
  for c in df.columns:
    for cand in candidates:
      if cand.lower() in c.lower():
        return c
  return None


def clean_num(series):
  return pd.to_numeric(
      series.astype(str)
      .str.replace(r"[^\d.]", "", regex=True)
      .replace("", np.nan),
      errors="coerce",
  )


def safe_options(series):
  vals = [
      str(v).strip()
      for v in series.dropna().unique()
      if str(v).strip() and str(v).strip().lower() not in ("nan", "none", "null")
  ]
  return sorted(set(vals))


@st.cache_data
def load_and_prepare_data():
  df = pd.read_csv("ملف المشروع.csv")

  price_col = find_col(
      df, ["price", "السعر", "السعر المطلوب", "amount", "total_price"]
  )
  area_col = find_col(
      df, ["area", "المساحة", "المساحة بالمتر مربع", "sqm", "size"]
  )
  city_col = find_col(
      df, ["city", "region", "المنطقة", "المدينة", "المنطقة / المدينة"]
  )
  type_col = find_col(
      df, ["type", "property_type", "نوع العقار", "نوع الوحدة المطلوبة"]
  )
  rooms_col = find_col(
      df, ["rooms", "bedrooms", "عدد الغرف", "الغرف", "عدد غرف النوم"]
  )
  baths_col = find_col(
      df, ["bathrooms", "baths", "عدد الحمامات", "الحمامات"]
  )

  work = pd.DataFrame()
  work["Price"] = clean_num(df[price_col]) if price_col else np.nan
  work["Area"] = clean_num(df[area_col]) if area_col else np.nan
  work["City"] = (
      df[city_col].astype(str).str.strip() if city_col else "غير محدد"
  )
  work["Type"] = (
      df[type_col].astype(str).str.strip() if type_col else "Apartment"
  )
  work["Rooms"] = clean_num(df[rooms_col]).fillna(3) if rooms_col else 3.0
  work["Baths"] = clean_num(df[baths_col]).fillna(2) if baths_col else 2.0

  work = work.dropna(subset=["Price", "Area"])
  work = work[(work["Price"] >= 150000) & (work["Area"] >= 20)].copy()
  work["Price_Per_Sqm"] = work["Price"] / work["Area"]
  work = work[
      (work["Price_Per_Sqm"] >= 2500) & (work["Price_Per_Sqm"] <= 200000)
  ].reset_index(drop=True)
  return work


df = load_and_prepare_data()


@st.cache_resource
def train_pricing_model(data):
  if len(data) < 15:
    return None, None, None
  features = pd.get_dummies(
      data[["Area", "Rooms", "Baths", "City", "Type"]],
      columns=["City", "Type"],
      drop_first=False,
  )
  X_train, X_test, y_train, y_test = train_test_split(
      features, data["Price"], test_size=0.2, random_state=42
  )
  model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
  model.fit(X_train, y_train)
  r2 = float(r2_score(y_test, model.predict(X_test))) if len(X_test) >= 5 else None
  metrics = {"r2": r2, "n_features": int(features.shape[1]), "n_rows": int(len(data))}
  return model, list(features.columns), metrics


model, feature_cols, model_metrics = train_pricing_model(df)


def predict_fair_price(area, rooms, baths, city, prop_type):
  city_df = df[df["City"] == city]
  type_city_df = city_df[city_df["Type"] == prop_type]
  base_subset = (
      type_city_df
      if len(type_city_df) >= 3
      else (city_df if len(city_df) >= 3 else df)
  )
  med_pps = float(base_subset["Price_Per_Sqm"].median())
  city_avg_pps = (
      float(city_df["Price_Per_Sqm"].mean())
      if len(city_df) > 0
      else float(df["Price_Per_Sqm"].mean())
  )
  city_med_pps = (
      float(city_df["Price_Per_Sqm"].median())
      if len(city_df) > 0
      else float(df["Price_Per_Sqm"].median())
  )
  city_avg_price = (
      float(city_df["Price"].mean())
      if len(city_df) > 0
      else float(df["Price"].mean())
  )

  if model is not None and feature_cols is not None:
    row = pd.DataFrame(0.0, index=[0], columns=feature_cols)
    if "Area" in row.columns:
      row.at[0, "Area"] = float(area)
    if "Rooms" in row.columns:
      row.at[0, "Rooms"] = float(rooms)
    if "Baths" in row.columns:
      row.at[0, "Baths"] = float(baths)
    city_key = f"City_{city}"
    type_key = f"Type_{prop_type}"
    if city_key in row.columns:
      row.at[0, city_key] = 1.0
    if type_key in row.columns:
      row.at[0, type_key] = 1.0
    ml_price = float(model.predict(row)[0])
    fair_price = 0.6 * ml_price + 0.4 * (med_pps * area)
  else:
    fair_price = med_pps * area

  fair_pps = fair_price / max(area, 1)
  low_bound = fair_price * 0.90
  high_bound = fair_price * 1.10
  return (
      fair_price,
      fair_pps,
      low_bound,
      high_bound,
      city_avg_pps,
      city_med_pps,
      city_avg_price,
      int(len(city_df)),
  )


def get_gemini_client():
  api_key = ""
  if "GEMINI_API_KEY" in st.secrets:
    api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
  elif os.environ.get("GEMINI_API_KEY"):
    api_key = str(os.environ["GEMINI_API_KEY"]).strip()

  if not api_key:
    raise ValueError(
        "مفتاح GEMINI_API_KEY غير مضبوط في Secrets. أضيفيه في App settings ->"
        " Secrets ثم أعيدي تشغيل التطبيق."
    )
  return genai.Client(api_key=api_key)


SYSTEM_INSTRUCTION = """
أنت المستشار العقاري الذكي لمشروع SEDA في السوق العقاري المصري، تتحدث بالعامية المصرية بأسلوب ودود واحترافي وواضح.
مهمتك مساعدة العملاء في تقييم الأسعار، ترشيح المناطق والوحدات حسب الميزانية، وتقديم نصائح استثمارية واقعية بناءً على إحصائيات السوق المرفقة.
نظّم إجابتك في نقاط واضحة واختم بنصيحة عملية مختصرة.
"""


def get_available_models(client):
  preferred = [
      "gemini-2.5-flash",
      "gemini-2.5-flash-lite",
      "gemini-2.0-flash",
      "gemini-2.0-flash-lite",
  ]
  discovered = []
  try:
    for m in client.models.list():
      name = getattr(m, "name", "") or ""
      clean_name = name.replace("models/", "").strip()
      actions = (
          getattr(m, "supported_actions", None)
          or getattr(m, "supported_generation_methods", None)
          or []
      )
      actions_str = " ".join(str(a).lower() for a in actions)
      if clean_name and ("generatecontent" in actions_str or not actions_str):
        discovered.append(clean_name)
  except Exception:
    pass

  ordered = []
  for p in preferred + discovered:
    if p and p not in ordered:
      ordered.append(p)
  return ordered


def ask_advisor(prompt_text):
  client = get_gemini_client()
  top_cities = (
      df.groupby("City")
      .agg(
          count=("Price", "count"),
          median_price=("Price", "median"),
          mean_price=("Price", "mean"),
          median_pps=("Price_Per_Sqm", "median"),
          min_price=("Price", "min"),
          max_price=("Price", "max"),
      )
      .sort_values("count", ascending=False)
      .head(15)
      .round(0)
      .to_dict(orient="index")
  )
  context = json.dumps(top_cities, ensure_ascii=False)
  full_prompt = (
      f"إحصائيات السوق العقاري المصري (العدد، وسيط السعر، متوسط السعر، وسيط سعر المتر، الحد الأدنى والأقصى):\n{context}\n\n"
      f"سؤال العميل: {prompt_text}"
  )

  models_to_try = get_available_models(client)
  last_err = None
  for model_name in models_to_try:
    try:
      resp = client.models.generate_content(
          model=model_name,
          contents=full_prompt,
          config={
              "system_instruction": SYSTEM_INSTRUCTION,
              "temperature": 0.4,
          },
      )
      if resp and resp.text:
        return resp.text
    except Exception as e:
      last_err = e
      continue

  raise RuntimeError(
      f"تعذر توليد الرد من الموديلات المتاحة ({models_to_try}). آخر خطأ: {last_err}"
  )


# --- Header & Tabs ---
st.title("منصة التسعير والترشيحات والاستشارات العقارية الذكية EG")
st.caption(
    "مؤشرات السوق • حاسبة التسعير الفوري • محرك الترشيحات حسب الميزانية •"
    " المستشار العقاري الذكي"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 مؤشرات السوق",
    "🧮 حاسبة التسعير الفوري",
    "🎯 الترشيحات حسب الميزانية",
    "🤖 المستشار العقاري الذكي",
])

with tab1:
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("عدد الوحدات المحللة", f"{len(df):,}")
  c2.metric("وسيط سعر المتر (Market)", f"{df['Price_Per_Sqm'].median():,.0f} EGP/m²")
  c3.metric("متوسط سعر المتر", f"{df['Price_Per_Sqm'].mean():,.0f} EGP/m²")
  c4.metric("متوسط سعر الوحدة", f"{df['Price'].mean():,.0f} EGP")

  if model_metrics:
    r2_val = f"{model_metrics['r2']:.2f}" if model_metrics["r2"] is not None else "غير متاح"
    st.caption(
        f"نموذج التسعير: Random Forest Regressor | عدد الميزات (Features): "
        f"{model_metrics['n_features']} | معامل التحديد (R²): {r2_val}"
    )

  st.subheader("أبرز المناطق حسب عدد الوحدات ومتوسط/وسيط سعر المتر")
  city_summary = (
      df.groupby("City")
      .agg(
          عدد_الوحدات=("Price", "count"),
          وسيط_سعر_المتر=("Price_Per_Sqm", "median"),
          متوسط_سعر_المتر=("Price_Per_Sqm", "mean"),
          متوسط_السعر=("Price", "mean"),
      )
      .sort_values("عدد_الوحدات", ascending=False)
      .head(15)
  )
  st.bar_chart(city_summary[["وسيط_سعر_المتر", "متوسط_سعر_المتر"]], width="stretch")
  st.dataframe(city_summary.round(0), width="stretch")

with tab2:
  st.subheader("حاسبة التسعير الفوري وتقييم السعر العادل")
  type_opts = safe_options(df["Type"]) or ["Apartment"]
  city_opts = safe_options(df["City"]) or ["Cairo"]

  col1, col2, col3 = st.columns(3)
  with col1:
    prop_type = st.selectbox("نوع العقار", type_opts)
    city = st.selectbox("المنطقة / المدينة", city_opts)
    finishing = st.selectbox(
        "مستوى التشطيب", ["تشطيب كامل", "نصف تشطيب", "بدون تشطيب"]
    )
  with col2:
    area = st.number_input(
        "المساحة (متر مربع)", min_value=25, max_value=2000, value=120, step=5
    )
    rooms = st.number_input("عدد الغرف", min_value=1, max_value=15, value=3)
    floor = st.number_input("الدور / الطابق", min_value=0, max_value=50, value=2)
  with col3:
    payment = st.selectbox("طريقة الدفع", ["كاش", "تقسيط", "كاش أو تقسيط"])
    baths = st.number_input("عدد الحمامات", min_value=1, max_value=10, value=2)
    delivery = st.selectbox(
        "مرحلة الاستلام", ["استلام فوري", "خلال سنة", "تحت الإنشاء"]
    )

  asking_price = st.number_input(
      "السعر المطلوب للبيع (جنيه مصري) - اختياري لتقييم الصفقة",
      min_value=0,
      value=0,
      step=100000,
  )

  if st.button(
      "احسب السعر العادل وقيم الصفقة", type="primary", width="stretch"
  ):
    (
        fair_p,
        fair_pps,
        low_p,
        high_p,
        city_avg_pps,
        city_med_pps,
        city_avg_price,
        city_count,
    ) = predict_fair_price(area, rooms, baths, city, prop_type)
    pps_diff = ((fair_pps - city_med_pps) / max(city_med_pps, 1)) * 100

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("السعر العادل المقدر", f"{fair_p:,.0f} EGP")
    m2.metric(
        "سعر المتر العادل",
        f"{fair_pps:,.0f} EGP/m²",
        delta=f"{pps_diff:+.1f}% عن وسيط المنطقة",
    )
    m3.metric("وسيط متر المنطقة", f"{city_med_pps:,.0f} EGP/m²")
    m4.metric("النطاق السعري العادل", f"{low_p/1e6:.2f}M - {high_p/1e6:.2f}M")

    st.markdown("#### 🔍 مقارنة سعر المتر والسعر الإجمالي")
    market_avg_pps = float(df["Price_Per_Sqm"].mean())
    market_med_pps = float(df["Price_Per_Sqm"].median())
    comp_df = pd.DataFrame(
        {
            "المستوى": [
                "الوحدة المحسوبة (المتوقع)",
                f"المنطقة ({city}) - المتوسط",
                f"المنطقة ({city}) - الوسيط",
                "السوق العام - المتوسط",
                "السوق العام - الوسيط",
            ],
            "سعر المتر (EGP/m²)": [
                round(fair_pps, 0),
                round(city_avg_pps, 0),
                round(city_med_pps, 0),
                round(market_avg_pps, 0),
                round(market_med_pps, 0),
            ],
            "السعر التقديري للمساحة (EGP)": [
                round(fair_p, 0),
                round(city_avg_pps * area, 0),
                round(city_med_pps * area, 0),
                round(market_avg_pps * area, 0),
                round(market_med_pps * area, 0),
            ],
            "وحدات مسجلة في المنطقة": [
                city_count,
                city_count,
                city_count,
                len(df),
                len(df),
            ],
        }
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    if asking_price > 0:
      diff_pct = ((asking_price - fair_p) / fair_p) * 100
      if diff_pct <= -10:
        st.success(
            f"✅ السعر المطلوب أقل من السعر العادل بحوالي {abs(diff_pct):.1f}%"
            " — صفقة ممتازة وتستحق الشراء."
        )
      elif diff_pct <= 10:
        st.info(
            f"ℹ️ السعر المطلوب متوازن وقريب جداً من السعر العادل (فرق"
            f" {diff_pct:+.1f}%)."
        )
      else:
        st.warning(
            f"⚠️ السعر المطلوب أعلى من السعر العادل بحوالي {diff_pct:.1f}% —"
            " يُنصح بالتفاوض لتقليل السعر."
        )

with tab3:
  st.subheader("اكتشف أفضل المناطق والصفقات المناسبة لميزانيتك")
  rec_type_opts = ["الكل"] + safe_options(df["Type"])
  b_col1, b_col2, b_col3, b_col4 = st.columns(4)
  budget = b_col1.number_input(
      "الميزانية المتاحة (جنيه)",
      min_value=200000,
      max_value=100000000,
      value=4000000,
      step=250000,
  )
  target_type = b_col2.selectbox(
      "نوع الوحدة المطلوبة", rec_type_opts, key="rec_type"
  )
  min_area = b_col3.number_input(
      "الحد الأدنى للمساحة (م²)", min_value=20, max_value=1000, value=90, step=10
  )
  sort_by = b_col4.selectbox(
      "ترتيب الترشيحات حسب",
      ["الأكثر وحدات متاحة", "الأقل في متوسط سعر المتر"],
  )

  if st.button(
      "رشّح لي أفضل المناطق والوحدات", type="primary", width="stretch"
  ):
    filtered = df[
        (df["Price"] <= budget * 1.05) & (df["Area"] >= min_area)
    ].copy()
    if target_type != "الكل":
      filtered = filtered[filtered["Type"] == target_type]

    if filtered.empty:
      st.warning(
          "لا توجد وحدات مطابقة بنفس الشروط حالياً؛ جرّب زيادة الميزانية أو"
          " تقليل الحد الأدنى للمساحة."
      )
    else:
      market_avg_pps = float(df["Price_Per_Sqm"].mean())
      recs = filtered.groupby("City").agg(
          الوحدات_المتاحة=("Price", "count"),
          متوسط_السعر=("Price", "mean"),
          متوسط_المساحة=("Area", "mean"),
          متوسط_سعر_المتر=("Price_Per_Sqm", "mean"),
      )
      recs["الفرق_عن_متوسط_السوق_%"] = (
          (recs["متوسط_سعر_المتر"] - market_avg_pps) / max(market_avg_pps, 1)
      ) * 100

      if sort_by == "الأقل في متوسط سعر المتر":
        recs = recs.sort_values("متوسط_سعر_المتر", ascending=True).head(10)
      else:
        recs = recs.sort_values("الوحدات_المتاحة", ascending=False).head(10)

      st.markdown("### 🏆 أبرز 3 ترشيحات لميزانيتك")
      top3 = recs.head(3)
      card_cols = st.columns(len(top3))
      for idx, (city_name, row_data) in enumerate(top3.iterrows()):
        with card_cols[idx]:
          st.markdown(
              f"""
              <div class="rec-card">
                <h4>#{idx + 1} {city_name}</h4>
                <p>🏢 <b>الوحدات المتاحة:</b> {int(row_data['الوحدات_المتاحة']):,} وحدة</p>
                <p>💰 <b>متوسط السعر:</b> {row_data['متوسط_السعر']:,.0f} EGP</p>
                <p>📐 <b>متوسط المساحة:</b> {row_data['متوسط_المساحة']:,.0f} م²</p>
                <p>📊 <b>سعر المتر:</b> {row_data['متوسط_سعر_المتر']:,.0f} EGP/m² ({row_data['الفرق_عن_متوسط_السوق_%']:+.1f}%)</p>
              </div>
              """,
              unsafe_allow_html=True,
          )

      st.markdown("### 📋 جدول المقارنة التفصيلي")
      display_recs = recs.copy()
      display_recs["متوسط_السعر"] = display_recs["متوسط_السعر"].round(0)
      display_recs["متوسط_المساحة"] = display_recs["متوسط_المساحة"].round(0)
      display_recs["متوسط_سعر_المتر"] = display_recs["متوسط_سعر_المتر"].round(0)
      display_recs["الفرق_عن_متوسط_السوق_%"] = display_recs[
          "الفرق_عن_متوسط_السوق_%"
      ].round(1)
      st.dataframe(display_recs, width="stretch")

      csv_bytes = display_recs.to_csv().encode("utf-8-sig")
      st.download_button(
          label="📥 تحميل الترشيحات بصيغة CSV",
          data=csv_bytes,
          file_name="seda_recommendations.csv",
          mime="text/csv",
      )

with tab4:
  st.subheader("🤖 المستشار العقاري الذكي - SEDA")
  st.caption("اختر سؤالاً جاهزاً للتجربة السريعة أو اكتب استفسارك مباشرة:")

  quick_questions = [
      "معايا 3,000,000 جنيه، إيه أفضل منطقة أشتري فيها شقة للاستثمار؟",
      "إيه الفرق بين الاستثمار في التجمع الخامس والشيخ زايد حالياً؟",
      "إزاي أعرف إن سعر الشقة المعروضة عليا عادل ومش مبالغ فيه؟",
      "أفضل اشتري وحدة استلام فوري ولا تحت الإنشاء في السوق الحالي؟",
  ]

  selected_quick = None
  q_cols = st.columns(2)
  for i, q_text in enumerate(quick_questions):
    if q_cols[i % 2].button(f"💡 {q_text}", key=f"quick_q_{i}", width="stretch"):
      selected_quick = q_text

  st.divider()

  if "messages" not in st.session_state:
    st.session_state.messages = []

  for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
      st.markdown(
          f"<div dir='rtl' style='text-align: right;'>{msg['content']}</div>",
          unsafe_allow_html=True,
      )

  typed_q = st.chat_input(
      "اكتب سؤالك هنا... مثلاً: معايا 4000000 جنيه إيه اقتراحك ليا للاستثمار؟"
  )
  active_query = selected_quick or typed_q

  if active_query:
    st.session_state.messages.append({"role": "user", "content": active_query})
    with st.chat_message("user"):
      st.markdown(
          f"<div dir='rtl' style='text-align: right;'>{active_query}</div>",
          unsafe_allow_html=True,
      )

    with st.chat_message("assistant"):
      with st.spinner("جاري تحليل السوق العقاري..."):
        try:
          reply = ask_advisor(active_query)
          st.markdown(
              f"<div dir='rtl' style='text-align: right;'>{reply}</div>",
              unsafe_allow_html=True,
          )
          st.session_state.messages.append(
              {"role": "assistant", "content": reply}
          )
        except Exception as e:
          st.error(f"حدثت مشكلة أثناء توليد الرد: {e}")
