# 🏠 SEDA Real Estate AI — Smart Enterprise Decision Architecture

**SEDA Real Estate AI** is an end-to-end intelligent real estate analytics, valuation, recommendation, and advisory platform built for the Egyptian real estate market. Developed as a graduation project under the **Digital Egypt Pioneers Initiative (DEPI) — Data Science & AI Track**.

🔗 **Live Demo:** [seda-real-estate-ai.streamlit.app](https://seda-real-estate-ai.streamlit.app)

---

## 📌 Project Overview

Navigating the Egyptian real estate market requires data-driven clarity to evaluate fair property prices, identify high-value neighborhoods within budget constraints, and receive tailored investment guidance. **SEDA Real Estate AI** bridges market data analytics, machine learning regression, and generative AI into a unified interactive web application.

---

## 🚀 Key Features

1. **📊 Market Intelligence Dashboard (`مؤشرات السوق`)**
   - Displays core market KPIs: total analyzed properties, market median price per square meter (`EGP/m²`), average price per square meter, and average unit price.
   - Compares **Median vs. Mean Price/Sqm** across top Egyptian regions to eliminate outlier distortion.
   - Surfaces live model evaluation metrics (`R²` score and active feature count).

2. **🧮 Instant Fair-Price Calculator (`حاسبة التسعير الفوري`)**
   - Predicts the fair market value of a property using a hybrid approach combining a trained **Random Forest Regressor** (`60%`) and local median price-per-square-meter benchmarks (`40%`).
   - Provides a `±10%` fair valuation range and benchmarks the unit against both regional and market averages/medians.
   - Evaluates seller asking prices to flag **Good Deals**, **Fairly Priced Units**, or **Overpriced Listings** with negotiation guidance.

3. **🎯 Budget-Based Smart Recommender (`الترشيحات حسب الميزانية`)**
   - Filters properties by available budget, property type, and minimum area (`m²`).
   - Highlights the **Top 3 Recommended Regions** in visual summary cards alongside percentage variance from the overall market average.
   - Supports dynamic sorting (by availability or lowest price/sqm) and one-click **CSV export**.

4. **🤖 Egyptian Arabic AI Real Estate Advisor (`المستشار العقاري الذكي`)**
   - Powered by **Google Gemini** (`google-genai` SDK) with dynamic model discovery and fallback handling.
   - Grounded in real-time aggregated market statistics (unit counts, median/mean prices, price/sqm, and price ranges) from the project dataset.
   - Communicates naturally in **Egyptian Arabic** and includes quick-prompt buttons for instant testing.

---

## 🛠️ Tech Stack

- **Frontend & Deployment:** Streamlit, Streamlit Cloud, Custom RTL CSS
- **Data Processing & Analysis:** Python, Pandas, NumPy
- **Machine Learning:** Scikit-learn (`RandomForestRegressor`, `train_test_split`, `R²` evaluation)
- **Generative AI:** Google Gemini API (`google-genai`)

---
:
## 📂 Repository Structure

- `app.py` — Main Streamlit application (UI, ML Engine, Recommender & Gemini Advisor)
- `ملف المشروع.csv` — Egyptian real estate market dataset
- `requirements.txt` — Python dependencies
- `README.md` — Project documentation

---

## ⚙️ Local Setup & Installation

1. **Clone the repository:**
   `git clone https://github.com/habibahamdy349-jpg/SEDA-Real-Estate-AI.git`
   `cd SEDA-Real-Estate-AI`

2. **Install dependencies:**
   `pip install -r requirements.txt`

3. **Configure your Gemini API Key:**
   Create `.streamlit/secrets.toml` and add:
   `GEMINI_API_KEY = "your_google_gemini_api_key_here"`

4. **Run the application:**
   `streamlit run app.py`

---

## 🇪🇬 نبذة مختصرة بالعربية

منصة **SEDA Real Estate AI** هي منصة ذكية لتحليل السوق العقاري المصري، وتقدير السعر العادل للوحدات العقارية باستخدام تعلم الآلة (**Random Forest**)، وترشيح أفضل المناطق المناسبة لميزانية العميل، بالإضافة إلى **مستشار عقاري ذكي** يتحدث بالعامية المصرية ومدعوم بنماذج **Google Gemini** ومربوط بإحصائيات السوق الفعلية.
