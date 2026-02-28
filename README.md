# 🏗️ AI-Powered Cycle Time Optimization for Precast Yards

> **Industrial-Grade Prototype · AI Decision Support System**  
> Suitable for presentation to construction technology companies (L&T, Shapoorji, Tata Projects)

---

## 📌 Project Overview

This system is a **data-driven decision support tool** that predicts concrete strength gain over time and recommends the most **cost-efficient curing strategy** for precast construction yards.

It combines **machine learning** (trained on the UCI Concrete Compressive Strength dataset) with **engineering cost models** to compare Normal vs Steam curing — enabling yard managers to make optimal, data-backed decisions.

---

## 🎯 Key Features

| Feature | Description |
|---|---|
| 🤖 ML Strength Prediction | Gradient Boosting (R² ≈ 0.94) predicts MPa at any age |
| ⏱️ Cycle Time Calculator | Casting + Curing + Demould + Reset time estimation |
| 💰 Cost Optimiser | Normal vs Steam curing — total cost per m³ |
| 📊 Interactive Dashboard | Streamlit UI with sliders, charts, and tables |
| 🧠 AI Recommendation | Automated strategy recommendation with reasoning |
| 📦 Scale Projection | Monthly and annual cost projection at user-defined volume |

---

## 🗂️ Project Structure

```
precast_optimizer/
│
├── data/
│   └── concrete_data.csv          # UCI Concrete Compressive Strength dataset
│
├── models/
│   ├── best_model.pkl             # Saved best ML pipeline (Gradient Boosting)
│   ├── feature_cols.json          # Feature column names used in training
│   └── metrics.json               # Model evaluation metrics (R², RMSE, MAE)
│
├── assets/
│   ├── eval_actual_vs_predicted.png  # Actual vs Predicted + Residual plot
│   ├── model_comparison.png          # R² and RMSE comparison across models
│   ├── feature_importance.png        # Random Forest feature importance
│   └── strength_vs_age.png           # Dataset: strength vs age scatter
│
├── app.py                         # 🚀 Main Streamlit dashboard
├── train_model.py                 # Model training + evaluation script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## ⚙️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  USER INPUTS (Streamlit Sidebar)                            │
│    • Cement content (kg/m³)    • Water-cement ratio         │
│    • Temperature (°C)           • Required strength (MPa)   │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│  STRENGTH PREDICTION ENGINE                                 │
│    UCI Dataset → Gradient Boosting Model (R²=0.94)          │
│    Predicts MPa at each hour for Normal & Steam curing      │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│  CYCLE TIME CALCULATOR                                      │
│    Cycle Time = Casting + Curing + Demoulding + Reset       │
│    Curing time = first hour predicted strength ≥ target     │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│  COST OPTIMISER                                             │
│    Total Cost = Material + Curing + Yard Holding            │
│    Compares Normal (₹200/h) vs Steam (₹500/h) curing        │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│  AI RECOMMENDATION ENGINE                                   │
│    Cost winner + Time winner → Dominant / Tradeoff logic    │
│    Monthly & Annual cost projection at custom volume        │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│  STREAMLIT DASHBOARD                                        │
│    KPI Cards | Strength Chart | Gantt | Cost Table | Rec.   │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9 or above
- pip (Python package manager)

### Step 1 — Clone / Extract the project

```bash
# If cloning from GitHub:
git clone https://github.com/your-org/precast-optimizer.git
cd precast-optimizer

# Or extract zip and navigate to folder:
cd precast_optimizer
```

### Step 2 — Create virtual environment (recommended)

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Train the ML model

```bash
python train_model.py
```

This will:
- Download the UCI Concrete Compressive Strength dataset
- Train 3 models: Linear Regression, Random Forest, Gradient Boosting
- Print R², RMSE, MAE for all models
- Save the best model to `models/best_model.pkl`
- Generate evaluation plots in `assets/`

Expected output:
```
★ Best Model → Gradient Boosting
  R²  : 0.9433
  RMSE: 4.1140 MPa
  MAE : 2.7172 MPa
```

### Step 5 — Launch the Streamlit app

```bash
streamlit run app.py
```

Open browser at: **http://localhost:8501**

---

## 📊 Dataset

**UCI Concrete Compressive Strength Dataset**
- Source: https://archive.ics.uci.edu/ml/datasets/Concrete+Compressive+Strength
- Records: 1030 samples
- Features: Cement, Slag, Fly Ash, Water, Superplasticizer, Coarse/Fine Aggregate, Age
- Target: Compressive Strength (MPa)

### Features Used

| Feature | Unit | Description |
|---|---|---|
| cement | kg/m³ | Cement content in mix |
| slag | kg/m³ | Ground blast furnace slag |
| fly_ash | kg/m³ | Fly ash content |
| water | kg/m³ | Water content |
| superplasticizer | kg/m³ | Superplasticizer dosage |
| coarse_agg | kg/m³ | Coarse aggregate |
| fine_agg | kg/m³ | Fine aggregate |
| age_days | days | Curing age |
| wc_ratio | — | Water-cement ratio (engineered) |
| binder_content | kg/m³ | Total cementitious content (engineered) |

---

## 🤖 ML Model Performance

| Model | R² Score | RMSE (MPa) | MAE (MPa) |
|---|---|---|---|
| Linear Regression | 0.5848 | 11.13 | 8.83 |
| Random Forest | 0.9137 | 5.07 | 3.66 |
| **Gradient Boosting** ⭐ | **0.9433** | **4.11** | **2.72** |

> Model selection: Best test R² score. Gradient Boosting selected automatically.

---

## 💡 Prototype Assumptions

| Parameter | Value |
|---|---|
| Casting time | 2 hours |
| Demoulding time | 1 hour |
| Reset time | 1 hour |
| Steam curing speed factor | 1.30× (30% faster strength gain) |
| Normal curing cost | ₹200/hour |
| Steam curing cost | ₹500/hour |
| Yard holding cost | ₹300/hour |
| Material base cost | ₹3,500/m³ |

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| Dashboard | Streamlit |
| ML Framework | scikit-learn |
| Data Processing | pandas, numpy |
| Visualisation | matplotlib, seaborn |
| Model Persistence | joblib |

---

## 📸 Dashboard Sections

1. **Hero Banner** — Input summary at a glance  
2. **KPI Cards** — Curing times, cycle times, time savings  
3. **Strength Gain Chart** — Normal vs Steam prediction curves  
4. **Milestone Table** — Predicted MPa at 6h, 12h, 24h, 48h, 72h, etc.  
5. **Gantt Chart** — Visual phase breakdown of cycle time  
6. **Cost Analysis** — Stacked bar chart + detailed cost table  
7. **AI Recommendation** — Data-backed strategy with reasoning  
8. **Scale Projection** — Monthly/annual cost at custom production volume  
9. **Model Info** — R², RMSE, MAE for all trained models  

---

## 🏭 Business Impact

For a precast yard producing **500 m³/month**, this system can:
- Identify optimal curing strategy automatically
- Reduce cycle time by up to **30%** with steam curing
- Project **annual savings of ₹10–30 Lakhs** depending on mix design
- Support data-driven decisions for yard managers

---

## 📄 License

Prototype — For demonstration and industrial presentation purposes.

---

## 🤝 Built For

**Construction Technology Companies** — L&T, Tata Projects, Shapoorji Pallonji, NCC Ltd., and similar industrial precast operators.

---

*Developed by AI Engineer · Python · scikit-learn · Streamlit*
