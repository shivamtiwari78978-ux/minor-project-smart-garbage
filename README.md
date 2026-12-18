# AI-Based Smart Garbage Classification & Collection System using CNN

A modular, deployment-ready smart municipal waste management web application built with **Python**, **TensorFlow/Keras (MobileNetV2)**, **SQLite**, and **Streamlit**. Designed as a 5th-semester B.Tech CSE Minor Project demonstrating end-to-end computer vision classification, municipal bin routing, real-time fill-level telemetry, and automated dispatch alerting.

---

## Problem Statement

Rapid urbanization generates massive volumes of mixed municipal solid waste. Manual sorting at collection points is slow, error-prone, and hazardous, causing recyclable materials (`cardboard`, `glass`, `metal`, `paper`, `plastic`) to end up in landfills alongside general trash—while fixed-schedule collection trucks either collect half-empty bins or miss overflowing ones.

This system addresses both challenges by:
1. **Automating waste classification** at disposal time using a lightweight **MobileNetV2 CNN** model.
2. **Enforcing smart bin segregation** into **Blue Bin (Dry Recyclable)** and **Red Bin (Non-Recyclable / Reject)**.
3. **Monitoring real-time bin fill levels** in **SQLite** and triggering automated **Collection Truck Dispatch** alerts when capacity reaches **≥ 80%**.

---

## System Architecture

```text
Image Input (Upload / Live Camera)
        │
        ▼
Preprocessing (utils.py)
  ├─ EXIF orientation fix + RGB conversion
  ├─ Resize to (224, 224, 3)
  └─ Normalize pixel intensities to [0.0, 1.0]
        │
        ▼
CNN Inference Engine (utils.py)
  ├─ Cached MobileNetV2 (`model/waste_classifier.h5` via @st.cache_resource)
  └─ Safe deterministic fallback predictor if `.h5` model is absent
        │
        ▼
Municipal Bin Routing
  ├─ Blue Bin (Dry Recyclable): cardboard, glass, metal, paper, plastic
  └─ Red Bin (Non-Recyclable / Reject): trash
        │
        ▼
SQLite Persistence & Analytics (database.py -> waste_logs.db)
  ├─ Logs: id, timestamp, waste_class, confidence, bin_type, is_emptied
  ├─ Simulates 10 items = 100% capacity per bin
  └─ Triggers red alert banner at ≥ 80% fill level + staff "Empty Bins" reset
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend & Dashboard** | Streamlit (`1.68.0`) |
| **Deep Learning / CNN** | TensorFlow CPU (`2.22.0`), Keras MobileNetV2 |
| **Image Processing** | Pillow (`PIL`), NumPy |
| **Data & Analytics** | Pandas, Streamlit native charts |
| **Database** | SQLite3 (`waste_logs.db`) |
| **Deployment Target** | Streamlit Community Cloud / Local Python `venv` |

---

## Project Structure

```text
MINOR PROJECT/
├── app.py              # Main Streamlit multi-tab dashboard
├── database.py         # SQLite schema, scan logging, fill-level & reset handlers
├── utils.py            # Preprocessing, cached MobileNetV2 loader, mock fallback & bin mapping
├── requirements.txt    # Pinned lightweight dependencies (tensorflow-cpu)
├── .gitignore          # Excludes __pycache__, .env, *.db, and virtual environments
├── README.md           # Project documentation & deployment guide
└── model/              # Optional directory for trained waste_classifier.h5 weights
```

---

## Local Setup & Running Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/shivamtiwari78978-ux/minor-project-smart-garbage.git
cd minor-project-smart-garbage
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Add Your Trained CNN Model
Place your trained 6-class Keras MobileNetV2 model at:
```text
model/waste_classifier.h5
```
Expected model contract:
- Input shape: `(None, 224, 224, 3)` with values normalized to `[0.0, 1.0]`
- Output classes (in exact index order): `['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']`

> **Note:** If `model/waste_classifier.h5` is not present yet, the application automatically switches to a safe **Demo Fallback Predictor** and displays a clear warning banner so the entire UI, database logging, and analytics pipeline can still be demonstrated and tested.

### 5. Launch the Application
```bash
python -m streamlit run app.py
```
*(Or simply `streamlit run app.py` where `.exe` entry-point scripts are permitted.)*
Then open `http://localhost:8501` in your browser.

---

## Dashboard Tabs Overview

1. **📸 Live Waste Scanner**
   - Supports both **File Upload** (`jpg`, `jpeg`, `png`) and **Live Camera** (`st.camera_input`).
   - Displays predicted waste category, confidence progress bar, 6-class probability breakdown, color-coded Blue/Red bin disposal guidance, and a **Log to Collection Bin** button.
2. **📊 Municipal Collection Analytics**
   - Displays live **Blue Bin** and **Red Bin** fill-level progress bars (`10 items = 100%`).
   - Triggers a prominent **⚠️ Collection Truck Dispatch Required** alert whenever any bin reaches **≥ 80%**.
   - Visualizes collected waste counts by category, shows recent scan history from SQLite, and provides an **Empty Bins (Reset)** action for municipal staff.
3. **🧠 Model Architecture & Viva Info**
   - Summarizes the end-to-end MobileNetV2 pipeline, tensor preprocessing steps, bin routing rules, and a side-by-side comparison table (**Custom 3-Layer CNN vs. MobileNetV2 Transfer Learning**) for B.Tech viva preparation.

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including `app.py`, `database.py`, `utils.py`, `requirements.txt`, `.gitignore`, `README.md`, and optionally `model/waste_classifier.h5`) to GitHub.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings**, choose Python **3.12** (or **3.11** / **3.13** / **3.14**, all compatible with `tensorflow-cpu==2.22.0`).
5. Click **Deploy**.
