import json
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from groq import Groq
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine, text
import joblib

warnings.filterwarnings('ignore')

app = FastAPI()

# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_engine():
    return create_engine("postgresql+psycopg2://wiwin:wiwin@localhost:5432/dvdrental")

engine = get_engine()

# ==========================================
# DATA LOADING & PROCESSING
# ==========================================

_data_cache = None
_last_load_time = None

def load_data():
    global _data_cache, _last_load_time
    now = datetime.now()

    if _data_cache is not None and _last_load_time is not None:
        if (now - _last_load_time).total_seconds() < 300:
            return _data_cache

    query = """
    SELECT c.customer_id, c.first_name, c.last_name, c.store_id,
           p.payment_id, p.amount, p.payment_date,
           f.film_id, f.title, f.rating, f.length,
           cat.name AS category
    FROM customer c
    LEFT JOIN payment p ON c.customer_id = p.customer_id
    LEFT JOIN rental r ON p.rental_id = r.rental_id
    LEFT JOIN inventory i ON r.inventory_id = i.inventory_id
    LEFT JOIN film f ON i.film_id = f.film_id
    LEFT JOIN film_category fc ON f.film_id = fc.film_id
    LEFT JOIN category cat ON fc.category_id = cat.category_id
    """
    df = pd.read_sql(query, engine)
    df['payment_date'] = pd.to_datetime(df['payment_date'])
    df['date'] = df['payment_date'].dt.date
    df['month'] = df['payment_date'].dt.to_period('M')
    df['hour'] = df['payment_date'].dt.hour
    df['day_of_week'] = df['payment_date'].dt.day_name()

    _data_cache = df
    _last_load_time = now
    return df


def load_film_prices():
    return pd.read_sql("SELECT f.title, f.rental_rate FROM film f", engine)


def compute_rfm(_df):
    snapshot_date = _df['payment_date'].max() + pd.Timedelta(days=1) if not _df['payment_date'].isna().all() else datetime.now()
    
    rfm = _df.groupby('customer_id').agg(
        recency=('payment_date', lambda x: (snapshot_date - x.max()).days if not x.isna().all() else 365),
        frequency=('payment_id', lambda x: x.count() if not x.isna().all() else 0),
        monetary=('amount', lambda x: x.sum() if not x.isna().all() else 0),
        name=('first_name', 'first'),
        last_name=('last_name', 'first'),
        store_id=('store_id', 'first')
    ).reset_index()

    def r_score(r):
        if r <= 1: return 5
        elif r <= 4: return 4
        elif r <= 14: return 3
        elif r <= 34: return 2
        else: return 1

    def f_score(f):
        if f >= 29: return 5
        elif f >= 25: return 4
        elif f >= 23: return 3
        elif f >= 21: return 2
        elif f >= 7: return 1
        else: return 0

    def m_score(m):
        if m >= 122: return 5
        elif m >= 107: return 4
        elif m >= 94: return 3
        elif m >= 82: return 2
        elif m >= 28: return 1
        else: return 0

    rfm['r_score'] = rfm['recency'].apply(r_score)
    rfm['f_score'] = rfm['frequency'].apply(f_score)
    rfm['m_score'] = rfm['monetary'].apply(m_score)
    rfm['rfm_score'] = rfm['r_score'] + rfm['f_score'] + rfm['m_score']

    def segment(row):
        if row['rfm_score'] >= 13: return 'Very Loyal'
        elif row['rfm_score'] >= 10: return 'Loyal'
        elif row['f_score'] >= 3 and row['r_score'] <= 2: return 'At Risk'
        elif row['rfm_score'] <= 6: return 'Low Value'
        else: return 'Promising'

    rfm['segment'] = rfm.apply(segment, axis=1)
    return rfm


def compute_churn(_df):
    snapshot_date = _df['payment_date'].max()
    churn_threshold = 30
    cust = _df.groupby('customer_id').agg(
        last_purchase=('payment_date', 'max'),
        frequency=('payment_id', 'count'),
        monetary=('amount', 'sum'),
        first_purchase=('payment_date', 'min'),
        name=('first_name', 'first'),
        last_name=('last_name', 'first'),
        fav_category=('category', lambda x: x.value_counts().index[0]),
        store_id=('store_id', 'first')
    ).reset_index()
    cust['recency'] = (snapshot_date - cust['last_purchase']).dt.days
    cust['tenure_days'] = (cust['last_purchase'] - cust['first_purchase']).dt.days
    cust['avg_spend'] = cust['monetary'] / cust['frequency']
    cust['churned'] = (cust['recency'] > churn_threshold).astype(int)
    cust['churn_risk_pct'] = (cust['recency'] / cust['recency'].max() * 100).round(1)

    def risk_label(r):
        if r > 66: return 'High'
        elif r > 33: return 'Medium'
        else: return 'Low'

    cust['risk_level'] = cust['churn_risk_pct'].apply(risk_label)
    return cust


# ==========================================
# DATA HELPERS FOR API
# ==========================================

def get_rfm_data(engine):
    df = load_data()
    return compute_rfm(df)

def get_churn_data(engine):
    df = load_data()
    return compute_churn(df)

def get_kpi_metrics(engine):
    df = load_data()
    churn_df = compute_churn(df)
    return {
        "total_revenue": float(df['amount'].sum()),
        "total_customers": int(df['customer_id'].nunique()),
        "total_films": int(df['title'].nunique()),
        "total_rentals": int(df['payment_id'].count()),
        "churn_rate": float(churn_df['churned'].mean() * 100)
    }

def get_daily_revenue(engine, store_id="All Stores"):
    df = load_data()
    if store_id != "All Stores":
        df = df[df['store_id'] == int(store_id)]
    daily = df.groupby('date')['amount'].sum().reset_index()
    return daily

def get_category_revenue(engine, store_id="All Stores"):
    df = load_data()
    if store_id != "All Stores":
        df = df[df['store_id'] == int(store_id)]
    cat_rev = df.groupby('category')['amount'].sum().reset_index()
    cat_rev.columns = ['category', 'revenue']
    return cat_rev

def get_busy_days_data(engine, store_id="All Stores"):
    df = load_data()
    if store_id != "All Stores":
        df = df[df['store_id'] == int(store_id)]

    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    avg_rev = df.groupby('day_of_week')['amount'].sum() / df.groupby('day_of_week')['date'].nunique()
    avg_rev = avg_rev.reindex(day_order).fillna(0)
    avg_cust = df.groupby(['day_of_week', 'date'])['customer_id'].nunique().groupby('day_of_week').mean()
    avg_cust = avg_cust.reindex(day_order).fillna(0)

    return {
        "days": day_order,
        "avg_revenue": avg_rev.tolist(),
        "avg_customers": avg_cust.tolist()
    }

def get_top_films(engine, n=10):
    df = load_data()
    top_films = df.groupby('title')['amount'].sum().reset_index()
    top_films.columns = ['title', 'revenue']
    return top_films.sort_values('revenue', ascending=False).head(n)


# ==========================================
# GLOBAL STATE (FOR MODELS)
# ==========================================

_clf = None
_features = ['recency', 'frequency', 'monetary', 'avg_spend', 'tenure_days']

def train_churn_model():
    global _clf
    df = load_data()
    churn_df = compute_churn(df)
    cm_df = churn_df[_features + ['churned']].dropna()
    X = cm_df[_features]
    y = cm_df['churned']
    if len(y.unique()) >= 2:
        _clf = RandomForestClassifier(n_estimators=100, random_state=42)
        _clf.fit(X, y)
        # Save model after training
        joblib.dump(_clf, 'churn_model.pkl')
        print("Churn model trained and saved to churn_model.pkl.")


# ==========================================
# API ENDPOINTS
# ==========================================

@app.on_event("startup")
def startup_event():
    train_churn_model()

@app.get("/")
def serve_html():
    return FileResponse("index.html")

@app.get("/api/kpis")
def get_kpis_route():
    return get_kpi_metrics(engine)

@app.get("/api/store-analysis")
def get_store_analysis(store_id: str = "All Stores"):
    df = load_data()
    if store_id != "All Stores":
        try:
            sid = int(store_id)
            df = df[df['store_id'] == sid]
        except:
            pass

    daily = df.groupby('date')['amount'].sum().reset_index()
    daily['date'] = daily['date'].astype(str)

    heat_data = df.groupby(['day_of_week', 'hour'])['amount'].sum().reset_index()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pivot = heat_data.pivot(index='day_of_week', columns='hour', values='amount').fillna(0)
    pivot = pivot.reindex([d for d in day_order if d in pivot.index])

    all_df = load_data()
    store_rev = all_df.groupby('store_id')['amount'].sum().reset_index()
    store_rev.columns = ['Store', 'Revenue']
    store_rev['Store'] = store_rev['Store'].apply(lambda x: f"Store {x}")

    return {
        "daily_revenue": daily.to_dict(orient='records'),
        "heatmap": pivot.to_dict(orient='index'),
        "store_comparison": store_rev.to_dict(orient='records'),
        "metrics": {
            "total": float(daily['amount'].sum()) if not daily.empty else 0,
            "peak": float(daily['amount'].max()) if not daily.empty else 0,
            "avg": float(daily['amount'].mean()) if not daily.empty else 0
        }
    }

@app.get("/api/busy-days")
def get_busy_days(store_id: str = "All Stores"):
    df = load_data()
    if store_id != "All Stores":
        df = df[df['store_id'] == int(store_id)]

    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    dow_rev_avg = df.groupby('day_of_week')['amount'].mean().reindex(day_order).fillna(0).reset_index()
    dow_cust = df.groupby(['day_of_week', 'date'])['customer_id'].nunique().reset_index()
    dow_cust_avg = dow_cust.groupby('day_of_week')['customer_id'].mean().reindex(day_order).fillna(0).reset_index()

    df['is_weekend'] = df['day_of_week'].isin(['Saturday', 'Sunday'])
    wt_rev = df.groupby('is_weekend')['amount'].mean().to_dict()
    wt_cust = df.groupby(['is_weekend', 'date'])['customer_id'].nunique().groupby('is_weekend').mean().to_dict()

    return {
        "days": day_order,
        "avg_revenue": dow_rev_avg['amount'].tolist(),
        "avg_customers": dow_cust_avg['customer_id'].tolist(),
        "weekday_weekend_rev": [wt_rev.get(False, 0), wt_rev.get(True, 0)],
        "weekday_weekend_cust": [wt_cust.get(False, 0), wt_cust.get(True, 0)]
    }

@app.get("/api/rfm")
def get_rfm(store_id: str = "All Stores"):
    df = load_data()
    rfm_df = compute_rfm(df)

    if store_id != "All Stores":
        cust_store = df[['customer_id', 'store_id']].drop_duplicates()
        rfm_df = rfm_df.merge(cust_store, on='customer_id')
        rfm_df = rfm_df[rfm_df['store_id'] == int(store_id)]

    segments = rfm_df['segment'].value_counts().to_dict()
    seg_rev = rfm_df.groupby('segment')['monetary'].sum().to_dict()

    return {
        "segments": segments,
        "revenue": seg_rev,
        "customers": rfm_df.to_dict(orient='records')
    }

@app.get("/api/churn")
def get_churn(store_id: str = "All Stores"):
    df = load_data()
    churn_df = compute_churn(df)

    if store_id != "All Stores":
        cust_store = df[['customer_id', 'store_id']].drop_duplicates()
        churn_df = churn_df.merge(cust_store, on='customer_id')
        churn_df = churn_df[churn_df['store_id'] == int(store_id)]

    risk_counts = churn_df['risk_level'].value_counts().to_dict()
    cat_churn = churn_df.merge(df[['customer_id', 'category']].drop_duplicates(), on='customer_id')
    cc = cat_churn.groupby('category')['churned'].mean().sort_values(ascending=False).to_dict()

    return {
        "risk_counts": risk_counts,
        "churn_by_category": cc,
        "customers": churn_df.to_dict(orient='records'),
        "summary": {
            "total": int(len(churn_df)),
            "churned": int(churn_df['churned'].sum()),
            "high_risk": int((churn_df['risk_level'] == 'High').sum())
        }
    }

@app.get("/api/film-analysis")
def get_film_analysis(store_id: str = "All Stores"):
    df = load_data()
    if store_id != "All Stores":
        df = df[df['store_id'] == int(store_id)]

    top_films = df.groupby('title')['amount'].sum().sort_values(ascending=False).head(20).reset_index()
    top_films.columns = ['title', 'revenue']
    cat_rev = df.groupby('category')['amount'].sum().sort_values(ascending=False).reset_index()
    cat_rev.columns = ['category', 'revenue']

    return {
        "top_films": top_films.to_dict(orient='records'),
        "category_revenue": cat_rev.to_dict(orient='records'),
        "all_films": df[['film_id', 'title']].drop_duplicates().sort_values('title').to_dict(orient='records')
    }

@app.get("/api/film-detail")
def get_film_detail(film_id: int, store_id: str = "All Stores"):
    df = load_data()
    if store_id != "All Stores":
        df = df[df['store_id'] == int(store_id)]

    query = f"SELECT title, description, release_year, rating, length, special_features FROM film WHERE film_id = {film_id}"
    film_info = pd.read_sql(query, engine)

    if film_info.empty:
        raise HTTPException(status_code=404, detail="Film not found")

    title = str(film_info.at[0, 'title'])
    description = str(film_info.at[0, 'description']) if film_info.at[0, 'description'] else "No description available."
    release_year = int(film_info.at[0, 'release_year']) if film_info.at[0, 'release_year'] else None
    rating = str(film_info.at[0, 'rating']) if film_info.at[0, 'rating'] else "N/A"
    length = int(film_info.at[0, 'length']) if film_info.at[0, 'length'] else 0
    special_features = str(film_info.at[0, 'special_features']) if film_info.at[0, 'special_features'] else "None"

    film_df = df[df['film_id'] == film_id]

    if not film_df.empty:
        monthly = film_df.groupby(pd.Grouper(key='payment_date', freq='M'))['amount'].sum().reset_index()
        monthly['month'] = monthly['payment_date'].dt.strftime('%b %Y')
        trend_data = monthly[['month', 'amount']].to_dict(orient='records')
        category = film_df['category'].iloc[0]
    else:
        trend_data = []
        cat_query = f"""
        SELECT c.name FROM category c
        JOIN film_category fc ON c.category_id = fc.category_id
        WHERE fc.film_id = {film_id}
        """
        cat_info = pd.read_sql(cat_query, engine)
        category = cat_info['name'].iloc[0] if not cat_info.empty else "N/A"

    return {
        "title": title,
        "description": description,
        "release_year": release_year,
        "rating": rating,
        "length": length,
        "special_features": special_features,
        "total_revenue": float(film_df['amount'].sum()) if not film_df.empty else 0,
        "rental_count": int(len(film_df)) if not film_df.empty else 0,
        "avg_per_rental": float(film_df['amount'].mean()) if not film_df.empty else 0,
        "monthly_trend": trend_data,
        "category": category
    }

@app.get("/api/film-list")
def get_film_list():
    df = pd.read_sql("SELECT film_id, title FROM film", engine)
    return df.to_dict(orient='records')

@app.get("/api/customer-list")
def get_customer_list(store_id: str = "All Stores"):
    df = load_data()
    if store_id != "All Stores":
        df = df[df['store_id'] == int(store_id)]

    cust_list = df[['customer_id', 'first_name', 'last_name']].drop_duplicates()
    cust_list['name'] = cust_list['first_name'] + " " + cust_list['last_name']
    return cust_list[['customer_id', 'name']].sort_values('name').to_dict(orient='records')

@app.get("/api/customer-detail")
def get_customer_detail(customer_id: int):
    df = load_data()
    cust_df = df[df['customer_id'] == customer_id]
    if cust_df.empty:
        raise HTTPException(status_code=404, detail="Customer not found")

    daily = cust_df.groupby('date')['amount'].sum().reset_index()
    daily['date'] = daily['date'].astype(str)
    top_films = cust_df.groupby('title')['amount'].sum().sort_values(ascending=False).head(10).reset_index()
    cat_split = cust_df.groupby('category')['amount'].sum().sort_values(ascending=False).reset_index()

    return {
        "name": f"{cust_df['first_name'].iloc[0]} {cust_df['last_name'].iloc[0]}",
        "total_spent": float(cust_df['amount'].sum()),
        "transactions": int(len(cust_df)),
        "fav_category": cust_df['category'].value_counts().index[0],
        "daily_trend": daily.to_dict(orient='records'),
        "top_films": top_films.to_dict(orient='records'),
        "category_split": cat_split.to_dict(orient='records')
    }


# ==========================================
# PREDICTION & FORECASTING
# ==========================================

@app.get("/api/forecast-store")
def forecast_store(target_date: str, store_ids: str):
    sids = [int(x) for x in store_ids.split(',')]
    df = load_data()
    target_dt = pd.to_datetime(target_date)
    target_ord = target_dt.toordinal()
    results = []

    for sid in sids:
        s_df = df[df['store_id'] == sid]

        rev_daily = s_df.groupby('date')['amount'].sum().reset_index()
        rev_daily['ordinal'] = pd.to_datetime(rev_daily['date']).map(datetime.toordinal)
        if len(rev_daily) >= 5:
            model = LinearRegression()
            model.fit(rev_daily[['ordinal']], rev_daily['amount'])
            pred_rev = max(0, float(model.predict([[target_ord]])[0]))
        else:
            pred_rev = float(rev_daily['amount'].mean())

        cust_daily = s_df.groupby('date')['customer_id'].nunique().reset_index()
        cust_daily['ordinal'] = pd.to_datetime(cust_daily['date']).map(datetime.toordinal)
        if len(cust_daily) >= 5:
            model_c = LinearRegression()
            model_c.fit(cust_daily[['ordinal']], cust_daily['customer_id'])
            pred_cust = max(0, int(model_c.predict([[target_ord]])[0]))
        else:
            pred_cust = int(cust_daily['customer_id'].mean())

        genre_rev = s_df.groupby('category')['amount'].sum().sort_values(ascending=False)
        results.append({
            "store": f"Store {sid}",
            "predicted_revenue": round(pred_rev, 2),
            "predicted_customers": pred_cust,
            "top_genre": genre_rev.index[0] if not genre_rev.empty else "N/A",
            "genre_ranking": genre_rev.index.tolist()
        })

    return results

@app.get("/api/forecast-genre")
def forecast_genre(target_date: str, store_id: str = "All Stores"):
    df = load_data()
    if store_id != "All Stores":
        df = df[df['store_id'] == int(store_id)]

    target_dt = pd.to_datetime(target_date)
    target_ord = target_dt.toordinal()
    genres = sorted(df['category'].unique().tolist())
    results = []

    for g in genres:
        g_df = df[df['category'] == g].groupby('date')['amount'].sum().reset_index()
        g_df['ordinal'] = pd.to_datetime(g_df['date']).map(datetime.toordinal)
        hist_avg = float(g_df['amount'].mean())
        if len(g_df) >= 5:
            model = LinearRegression()
            model.fit(g_df[['ordinal']], g_df['amount'])
            pred_rev = max(0, float(model.predict([[target_ord]])[0]))
        else:
            pred_rev = hist_avg

        results.append({
            "genre": g,
            "predicted_revenue": round(pred_rev, 2),
            "historical_avg": round(hist_avg, 2),
            "trend": "Up" if pred_rev > hist_avg else "Down"
        })

    return sorted(results, key=lambda x: x['predicted_revenue'], reverse=True)


class PredictionInput(BaseModel):
    recency: int
    frequency: int
    monetary: float
    avg_spend: float
    tenure: int

@app.post("/api/predict-churn")
def predict_churn(inp: PredictionInput):
    if _clf is None:
        raise HTTPException(status_code=500, detail="Model not trained")

    input_data = pd.DataFrame(
        [[inp.recency, inp.frequency, inp.monetary, inp.avg_spend, inp.tenure]],
        columns=_features
    )
    prob = _clf.predict_proba(input_data)[0]
    pred = int(_clf.predict(input_data)[0])

    df = load_data()
    rfm_df = compute_rfm(df)

    def get_r_score(r):
        if r <= 1: return 5
        elif r <= 4: return 4
        elif r <= 14: return 3
        elif r <= 34: return 2
        else: return 1
    def get_f_score(f):
        if f >= 29: return 5
        elif f >= 25: return 4
        elif f >= 23: return 3
        elif f >= 21: return 2
        elif f >= 7: return 1
        else: return 0
    def get_m_score(m):
        if m >= 122: return 5
        elif m >= 107: return 4
        elif m >= 94: return 3
        elif m >= 82: return 2
        elif m >= 28: return 1
        else: return 0

    r = get_r_score(inp.recency)
    f = get_f_score(inp.frequency)
    m = get_m_score(inp.monetary)
    score = r + f + m

    segment = "Promising"
    if score >= 13: segment = "Very Loyal"
    elif score >= 10: segment = "Loyal"
    elif f >= 3 and r <= 2: segment = "At Risk"
    elif score <= 6: segment = "Low Value"

    return {
        "churn_probability": float(prob[1] * 100),
        "prediction": pred,
        "segment": segment,
        "rfm_scores": {"R": r, "F": f, "M": m, "Total": score}
    }

# ==========================================
# SMART CUSTOMER & MODEL MGMT API
# ==========================================

class NewCustomer(BaseModel):
    first_name: str
    last_name: str
    email: str
    store_id: int

@app.post("/api/model/train")
def train_model_api():
    global _data_cache, _last_load_time
    try:
        # Clear cache to force reload from DB
        _data_cache = None
        _last_load_time = None
        
        # Reload and Retrain
        train_churn_model()
        
        return {"message": "Model retrained successfully and data refreshed."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/customers/add")
def add_customer(cust: NewCustomer):
    try:
        # Get a valid address_id (just take the first one for simplicity in this demo)
        with engine.connect() as conn:
            addr_res = conn.execute(text("SELECT address_id FROM address LIMIT 1")).fetchone()
            address_id = addr_res[0] if addr_res else 1
            
            query = text("""
                INSERT INTO customer (store_id, first_name, last_name, email, address_id, activebool, active, create_date, last_update)
                VALUES (:sid, :fn, :ln, :em, :aid, true, 1, CURRENT_DATE, NOW())
                RETURNING customer_id
            """)
            result = conn.execute(query, {
                "sid": cust.store_id,
                "fn": cust.first_name,
                "ln": cust.last_name,
                "em": cust.email,
                "aid": address_id
            })
            new_id = result.fetchone()[0]
            conn.commit()
            
            return {"status": "success", "customer_id": new_id, "message": f"Customer {cust.first_name} added successfully."}
    except Exception as e:
        print(f"DEBUG: Error adding customer: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Database Error: {str(e)}")

@app.get("/api/model/status")
def get_model_status():
    global _clf
    exists = os.path.exists('churn_model.pkl')
    
    # Try to load if not in memory but file exists
    if _clf is None and exists:
        try:
            _clf = joblib.load('churn_model.pkl')
        except:
            pass

    status = "Active" if _clf is not None else "Not Trained"
    if not exists and _clf is None:
        status = "No Model Found"

    return {
        "status": status,
        "file_exists": exists,
        "model_type": "RandomForestClassifier" if _clf else None,
        "features": _features,
        "last_modified": datetime.fromtimestamp(os.path.getmtime('churn_model.pkl')).strftime('%Y-%m-%d %H:%M:%S') if exists else None
    }

# Model persistence is handled automatically via train_churn_model()


# ==========================================
# CHAT ENDPOINT (Groq AI)
# ==========================================

class ChatRequest(BaseModel):
    prompt: str
    history: list = []
    api_key: str = ""  # Groq key: gsk_...

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI analyst for the DVDRental business. "
    "Use the data metrics provided in the dashboard to answer questions."
)

GROQ_MODEL = "llama-3.3-70b-versatile"

@app.post("/api/chat")
async def chat_with_groq(req: ChatRequest):
    api_key = (req.api_key.strip() if req.api_key else None) \
              or os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return {
            "reply": "Groq Error: No API key set. Click '🔑 API Key' in the sidebar to add your Groq key (gsk_...).",
            "error_type": "no_key"
        }

    system_content = DEFAULT_SYSTEM_PROMPT
    messages = []

    for m in req.history:
        role = m.get("role", "")
        content = m.get("content", "")
        if not content:
            continue
        if role == "system":
            system_content = content
        elif role == "user":
            messages.append({"role": "user", "content": content})
        elif role in ("assistant", "model"):
            messages.append({"role": "assistant", "content": content})

    if messages and messages[-1]["role"] == "user":
        if messages[-1]["content"].strip() == req.prompt.strip():
            messages = messages[:-1]

    merged = []
    for msg in messages:
        if merged and merged[-1]["role"] == msg["role"]:
            merged[-1]["content"] += "\n" + msg["content"]
        else:
            merged.append(dict(msg))
    merged.append({"role": "user", "content": req.prompt})

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=4096,
            temperature=0.1,
            messages=[{"role": "system", "content": system_content}] + merged
        )
        text = response.choices[0].message.content or ""
        if text:
            return {"reply": text}
        return {"reply": "Groq returned an empty response. Please try again.", "error_type": "unknown"}

    except Exception as e:
        err_lower = str(e).lower()
        if "authentication" in err_lower or "401" in err_lower or "403" in err_lower or "invalid api key" in err_lower:
            return {"reply": "Groq API key is invalid or expired. Please update your key in settings.", "error_type": "invalid_key"}
        if "rate" in err_lower or "429" in err_lower or "quota" in err_lower or "limit" in err_lower:
            return {"reply": "Groq rate limit reached. Please wait a moment and try again.", "error_type": "quota"}
        if "credit" in err_lower or "billing" in err_lower:
            return {"reply": "Groq quota exceeded. Please check your plan at console.groq.com.", "error_type": "quota"}
        return {"reply": f"Groq Error: {str(e)}", "error_type": "unknown"}


# ==========================================
# ALL DATA ENDPOINT
# ==========================================

@app.get("/api/data")
def get_all_data():
    """Aggregate all data for initial dashboard load."""
    engine = get_engine()

    rfm_df = get_rfm_data(engine)
    rfm_list = rfm_df.to_dict(orient="records")

    churn_df = get_churn_data(engine)
    churn_json = churn_df.copy()
    for col in ['last_purchase', 'first_purchase']:
        if col in churn_json.columns:
            churn_json[col] = churn_json[col].astype(str)
    churn_list = churn_json.to_dict(orient="records")

    kpis = get_kpi_metrics(engine)
    store1_rev = get_daily_revenue(engine, 1).to_dict(orient="records")
    store2_rev = get_daily_revenue(engine, 2).to_dict(orient="records")
    cat_rev_1 = get_category_revenue(engine, 1).set_index('category')['revenue'].to_dict()
    cat_rev_2 = get_category_revenue(engine, 2).set_index('category')['revenue'].to_dict()
    busy_days = get_busy_days_data(engine, "All Stores")
    top_films = get_top_films(engine).to_dict(orient="records")
    churn_by_cat = churn_df.groupby('fav_category')['churned'].mean().to_dict()

    return {
        "rfmData": rfm_list,
        "churnData": churn_list,
        "kpis": kpis,
        "dailyRevStore1": {
            "dates": [r['date'].strftime('%Y-%m-%d') for r in store1_rev],
            "amounts": [r['amount'] for r in store1_rev]
        },
        "dailyRevStore2": {
            "dates": [r['date'].strftime('%Y-%m-%d') for r in store2_rev],
            "amounts": [r['amount'] for r in store2_rev]
        },
        "catRevStore1": cat_rev_1,
        "catRevStore2": cat_rev_2,
        "dayOfWeek": busy_days['days'],
        "avgRevDayAll": busy_days['avg_revenue'],
        "avgCustDayAll": busy_days['avg_customers'],
        "topFilms": top_films,
        "churnByCat": churn_by_cat
    }


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)