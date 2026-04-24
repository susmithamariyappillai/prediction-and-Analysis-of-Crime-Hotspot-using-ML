# 🚔 Tamil Nadu Crime Hotspot Analysis — Streamlit App

A full ML-powered crime hotspot prediction and analysis dashboard.

## 📁 Project Structure
```
crime_hotspot_app/
├── app.py                          ← Main Streamlit application
├── requirements.txt                ← Python dependencies
├── tamilnadu_crime_dataset_full.csv← Dataset (place here)
└── README.md
```

## 🚀 Setup & Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Place Dataset
Copy `tamilnadu_crime_dataset_full.csv` into the `crime_hotspot_app/` folder.

### 3. Run the App
```bash
cd crime_hotspot_app
streamlit run app.py
```
The app opens at **http://localhost:8501**

---

## 🗂️ Navigation Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | KPI cards, trend charts, severity summary, alerts |
| 📊 Crime Analysis | Heatmaps, district breakdowns, time patterns, correlations |
| 🗺️ Hotspot Map | Interactive Folium map — Heatmap / Clusters / KMeans |
| 🤖 Prediction | Crime type & risk level prediction with confidence scores |
| 📈 Statistics | District tables, time analysis, elbow clustering |

---

## 🤖 ML Models Used

| Model | Task | Notes |
|-------|------|-------|
| **Random Forest** | Crime type prediction | 150 trees, depth 12 |
| **Gradient Boosting** | High-risk event classification | 100 estimators |
| **KMeans Clustering** | Geographic hotspot detection | Configurable K |
| **DBSCAN** | Density-based spatial clustering | Used in statistics tab |

---

## 🎛️ Features
- **Sidebar filters** — Filter by Month, City, Crime Type, Severity
- **3 map modes** — Heatmap, Clustered Markers, KMeans Hotspots
- **Live prediction** — Input district/day/hour → get crime type + risk level
- **Feature importance** chart from Random Forest
- **Confusion matrix** on test split
- **Elbow method** to find optimal clusters
- Dark-themed modern UI

---

## 📦 Dataset Columns
`Date, Time, Latitude, Longitude, Crime_Type, Severity, District, City, Day_of_Week, Month`
