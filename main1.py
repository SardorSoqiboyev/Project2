import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Mijozlar Analitikasi", layout="wide")

st.markdown("""
    <style>
    /* Umumiy fon va matn interfeysi */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    }
    
    /* Elegant Sarlavha */
    .main-title {
        color: #f0f6fc;
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 2px;
        letter-spacing: -0.5px;
    }
    .sub-title {
        color: #8b949e;
        font-size: 14px;
        margin-bottom: 25px;
    }
    
    /* Korporativ Metrika Bloklari */
    div[data-testid="stMetric"] {
        background-color: #161b22;
        padding: 18px 20px !important;
        border-radius: 8px !important;
        border: 1px solid #30363d !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px !important;
        font-weight: 600 !important;
        color: #58a6ff !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 13px !important;
        color: #8b949e !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Form elementlari bezagi */
    .element-container {
        margin-bottom: 12px;
    }
    
    hr {
        border: 0;
        height: 1px;
        background-color: #30363d;
        margin: 20px 0;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-title'>Mijozlar Oqimi va Tizimli Risk Analitikasi</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Mashinali o'rganish algoritmlari asosida mijozlarning bankdan ketish ehtimolini tahlil qilish tizimi</div>", unsafe_allow_html=True)

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("Churn_Modelling.csv")
    except:
        np.random.seed(42)
        n = 1000
        df = pd.DataFrame({
            'CustomerId': range(1, n+1),
            'Surname': ['Mijoz']*n,
            'CreditScore': np.random.randint(450, 850, n),
            'Geography': np.random.choice(['Fransiya', 'Ispaniya', 'Germaniya'], n),
            'Gender': np.random.choice(['Erkak', 'Ayol'], n),
            'Age': np.random.randint(18, 75, n),
            'Tenure': np.random.randint(0, 11, n),
            'Balance': np.random.uniform(10000, 180000, n),
            'NumOfProducts': np.random.randint(1, 4, n),
            'HasCrCard': np.random.choice([0, 1], n),
            'IsActiveMember': np.random.choice([0, 1], n),
            'EstimatedSalary': np.random.uniform(30000, 140000, n),
            'Exited': np.random.choice([0, 1], n, p=[0.78, 0.22])
        })
    return df

df = load_data()

df['Geography'] = df['Geography'].replace({'France': 'Fransiya', 'Spain': 'Ispaniya', 'Germany': 'Germaniya'})
df['Gender'] = df['Gender'].replace({'Male': 'Erkak', 'Female': 'Ayol'})

df_clean = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, errors='ignore')

le_geo = LabelEncoder()
le_gender = LabelEncoder()
df_clean['Geography'] = le_geo.fit_transform(df_clean['Geography'])
df_clean['Gender'] = le_gender.fit_transform(df_clean['Gender'])

X = df_clean.drop('Exited', axis=1)
y = df_clean['Exited']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Umumiy Mijozlar Bazasi", f"{len(df):,} ta")
churn_rate = (df['Exited'].sum() / len(df)) * 100
m2.metric("Oqim (Churn Rate)", f"{churn_rate:.1f}%")
m3.metric("O'rtacha Kredit Balli", f"{df['CreditScore'].mean():.0f}")
m4.metric("Model Aniqlik Darajasi", f"{accuracy*100:.1f}%")

st.markdown("<hr>", unsafe_allow_html=True)

left_panel, right_panel = st.columns([1.1, 0.9], gap="large")

with left_panel:
    st.markdown("<h3 style='color: #f0f6fc; margin-top:0;'>📊 Trendlar va Omillar Tahlili</h3>", unsafe_allow_html=True)
    
    plt.style.use('dark_background')
    plt.rcParams['figure.facecolor'] = '#0d1117'
    plt.rcParams['axes.facecolor'] = '#161b22'
    plt.rcParams['axes.edgecolor'] = '#30363d'
    plt.rcParams['grid.color'] = '#21262d'
    
    fig1, ax1 = plt.subplots(figsize=(10, 4.2))
    sns.histplot(data=df, x='Age', hue='Exited', multiple='stack', ax=ax1, palette=['#58a6ff', '#f85149'], bins=25, alpha=0.8)
    ax1.set_title("Mijozlar Yoshi va Status Taqsimoti", color='#8b949e', fontsize=12, pad=10)
    ax1.set_xlabel("Mijoz Yoshi", color='#8b949e')
    ax1.set_ylabel("Mijozlar Soni", color='#8b949e')
    ax1.legend(["Ketgan", "Faol"], loc='upper right', frameon=False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    st.pyplot(fig1)
    
    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    importances = model.feature_importances_
    features_list = ['Kredit Balli', 'Hudud', 'Jinsi', 'Yoshi', 'Yillari', 'Balans', 'Mahsulotlar', 'Kredit Karta', 'Faollik', 'Maosh']
    feature_imp = pd.DataFrame({'Faktor': features_list, 'Ahamiyati': importances}).sort_values('Ahamiyati', ascending=False).head(5)
    
    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    sns.barplot(x='Ahamiyati', y='Faktor', data=feature_imp, palette='Blues_r', ax=ax2)
    ax2.set_title("Mijoz Ketishiga Ta'sir Etuvchi Eng Asosiy 5 Ta Omil", color='#8b949e', fontsize=12, pad=10)
    ax2.set_xlabel("Ta'sir kuchi darajasi", color='#8b949e')
    ax2.set_ylabel("", color='#8b949e')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    st.pyplot(fig2)

with right_panel:
    st.markdown("<h3 style='color: #f0f6fc; margin-top:0;'>🔮 Mijoz Riskini Baholash</h3>", unsafe_allow_html=True)
    
    c_in1, c_in2 = st.columns(2)
    
    with c_in1:
        input_age = st.slider("Mijoz yoshi", 18, 85, 38)
        input_geo = st.selectbox("Yashash hududi", df['Geography'].unique())
        input_gender = st.selectbox("Jinsi", df['Gender'].unique())
        input_score = st.slider("Kredit balli", 350, 850, 620)
    
    with c_in2:
        input_products = st.slider("Bank mahsulotlari soni", 1, 4, 1)
        input_tenure = st.slider("Bankdagi yillari (Tenure)", 0, 10, 4)
        input_balance = st.number_input("Hisob balansi ($)", min_value=0.0, value=65000.0, step=5000.0)
        input_salary = st.number_input("Yillik taxminiy maoshi ($)", min_value=0.0, value=50000.0, step=5000.0)
    
    input_active = st.checkbox("Mijoz tizimda faol (Active Member)", value=True)
    input_card = st.checkbox("Mijozning kredit kartasi bor", value=True)

    geo_enc = le_geo.transform([input_geo])[0]
    gender_enc = le_gender.transform([input_gender])[0]
    
    user_data = np.array([[input_score, geo_enc, gender_enc, input_age, input_tenure, 
                           input_balance, input_products, 1 if input_card else 0, 1 if input_active else 0, input_salary]])
    
    user_data_scaled = scaler.transform(user_data)
    risk_probability = model.predict_proba(user_data_scaled)[0][1] * 100

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
    st.markdown("#### Tahlil Natijasi:")

    if risk_probability >= 50:
        st.markdown(f"""
        <div style="background-color: #211515; padding: 18px; border: 1px solid #f85149; border-radius: 6px;">
            <span style="color: #f85149; font-weight: bold; font-size: 16px;">🔴 Diqqat: Yuqori risk aniqlandi ({risk_probability:.1f}%)</span>
            <p style="color: #c9d1d9; margin: 8px 0 0 0; font-size: 14px; line-height: 1.5;">
                Ushbu ko'rsatkichlar bilan mijozning bankdan ketish ehtimoli yuqori. Sodidlikni oshirish uchun zudlik bilan maxsus tarif yoki takliflar berilishi tavsiya etiladi.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background-color: #131f16; padding: 18px; border: 1px solid #56d364; border-radius: 6px;">
            <span style="color: #56d364; font-weight: bold; font-size: 16px;">🟢 Barqaror holat ({risk_probability:.1f}%)</span>
            <p style="color: #c9d1d9; margin: 8px 0 0 0; font-size: 14px; line-height: 1.5;">
                Mijozning ketish xavfi past. Amaldagi bank xizmatlari va muloqot tizimi joriy holatda saqlab qolinishi yetarli.
            </p>
        </div>
        """, unsafe_allow_html=True)