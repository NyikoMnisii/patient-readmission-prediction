# 📁 Project Structure

## Overview

```
PythonProject1/
│
├── 📊 Data & Original Files
│   ├── data/
│   │   ├── healthcare_readmission_prediction.py  # Original training script (unchanged)
│   │   ├── train_df.csv                          # Training dataset
│   │   ├── test_df.csv                           # Test dataset
│   │   ├── sample_submission.csv                 # Submission template
│   │   └── my_submission_random_aug.csv          # Generated predictions
│   │
│   └── app.py                                    # Original Flask skeleton (unused)
│
├── 🤖 Machine Learning Core
│   ├── train_and_save_model.py    # Train model and export artifacts
│   ├── model.pkl                   # Trained Random Forest model (generated)
│   ├── preprocessor.pkl            # Fitted data preprocessor (generated)
│   └── model_metadata.pkl          # Training statistics (generated)
│
├── 📊 Visualization Module
│   └── visuals.py                  # Reusable plotting functions
│
├── 🌐 Web Applications
│   ├── dashboard_app.py            # Streamlit interactive dashboard
│   └── api_server.py               # Flask REST API
│
├── 🧪 Testing & Examples
│   ├── test_api.py                 # Comprehensive API test suite
│   └── example_usage.py            # Programmatic usage examples
│
├── 🚀 Quick Launch Scripts (Windows)
│   ├── run_dashboard.bat           # Launch Streamlit dashboard
│   └── run_api.bat                 # Launch Flask API
│
├── 📚 Documentation
│   ├── README.md                   # Complete project documentation
│   ├── QUICKSTART.md               # 5-minute quick start guide
│   ├── PROJECT_STRUCTURE.md        # This file
│   └── requirements.txt            # Python dependencies
│
└── 🔧 Configuration
    ├── .gitignore                  # Git ignore patterns
    └── venv/                       # Virtual environment (created by user)
```

## 🔄 Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                         DATA PIPELINE                            │
└─────────────────────────────────────────────────────────────────┘

1️⃣ TRAINING PHASE
   train_df.csv ────┐
                    ├──> train_and_save_model.py ──┬──> model.pkl
   test_df.csv ─────┘                               ├──> preprocessor.pkl
                                                    └──> model_metadata.pkl

2️⃣ SERVING PHASE
   model.pkl ────────┬──> dashboard_app.py ──> Browser (localhost:8501)
   preprocessor.pkl ─┤
   metadata.pkl ─────┴──> api_server.py ──────> REST API (localhost:5000)

3️⃣ VISUALIZATION
   model.pkl ────────┬──> visuals.py ──> PNG images
   preprocessor.pkl ─┤
   metadata.pkl ─────┘
```

## 📦 Component Details

### 🤖 Core ML Components

| File | Purpose | Inputs | Outputs |
|------|---------|--------|---------|
| `train_and_save_model.py` | Train and save model | CSV data | PKL files |
| `model.pkl` | Trained model | - | Predictions |
| `preprocessor.pkl` | Data transformer | Raw data | Processed data |
| `model_metadata.pkl` | Training stats | - | Metadata dict |

### 🌐 Web Applications

| File | Framework | Port | Purpose |
|------|-----------|------|---------|
| `dashboard_app.py` | Streamlit | 8501 | Interactive UI |
| `api_server.py` | Flask | 5000 | REST API |

### 📊 Visualization

| File | Generates | Used By |
|------|-----------|---------|
| `visuals.py` | PNG charts | Dashboard, CLI |

### 🧪 Testing

| File | Purpose | Tests |
|------|---------|-------|
| `test_api.py` | API testing | 8 test cases |
| `example_usage.py` | Usage demos | 6 examples |

## 🔑 Key Features by Component

### 📊 Dashboard (`dashboard_app.py`)

**Features:**
- 4 interactive tabs
- Real-time predictions
- Confidence visualizations
- Feature importance charts
- Data distribution plots
- Modern UI with custom CSS

**Endpoints:** None (Streamlit handles routing)

**Dependencies:** streamlit, matplotlib, joblib

### 🔌 API (`api_server.py`)

**Endpoints:**
- `GET /` - Documentation
- `GET /health` - Health check
- `GET /model-info` - Model details
- `GET /example` - Example payload
- `POST /predict` - Single prediction
- `POST /batch-predict` - Batch predictions

**Dependencies:** flask, flask-cors, joblib

### 📊 Visualizations (`visuals.py`)

**Functions:**
- `plot_feature_importance()` - Top N features
- `plot_class_distribution()` - Before/after augmentation
- `plot_confusion_matrix()` - Model performance
- `plot_prediction_confidence()` - Probability bars
- `get_feature_names_from_preprocessor()` - Feature extraction

**Dependencies:** matplotlib, seaborn

## 🚀 Execution Order

### First Time Setup

```bash
1. pip install -r requirements.txt
2. python train_and_save_model.py
3. python visuals.py (optional)
```

### Running Applications

**Option A: Dashboard**
```bash
streamlit run dashboard_app.py
# or
./run_dashboard.bat
```

**Option B: API**
```bash
python api_server.py
# or
./run_api.bat
```

**Option C: Both (separate terminals)**
```bash
# Terminal 1
python api_server.py

# Terminal 2
streamlit run dashboard_app.py
```

### Testing

```bash
# Test API
python test_api.py

# Usage examples
python example_usage.py

# Generate visualizations
python visuals.py
```

## 📊 File Dependencies

```
train_and_save_model.py
  ├── requires: data/train_df.csv, data/test_df.csv
  └── generates: model.pkl, preprocessor.pkl, model_metadata.pkl

dashboard_app.py
  ├── requires: model.pkl, preprocessor.pkl, model_metadata.pkl
  ├── imports: visuals.py
  └── serves: Streamlit UI

api_server.py
  ├── requires: model.pkl, preprocessor.pkl, model_metadata.pkl
  └── serves: REST API

visuals.py
  ├── requires: model.pkl, preprocessor.pkl, model_metadata.pkl
  └── generates: PNG images

test_api.py
  ├── requires: api_server.py (running)
  └── generates: console output

example_usage.py
  ├── requires: model.pkl, preprocessor.pkl, model_metadata.pkl
  ├── imports: visuals.py
  └── generates: PNG images, console output
```

## 🎯 Feature Mapping

| Feature | Dashboard | API | CLI |
|---------|:---------:|:---:|:---:|
| Single prediction | ✅ | ✅ | ✅ |
| Batch prediction | ❌ | ✅ | ✅ |
| Feature importance | ✅ | ❌ | ✅ |
| Class distribution | ✅ | ❌ | ✅ |
| Confidence scores | ✅ | ✅ | ✅ |
| Model info | ✅ | ✅ | ✅ |
| Interactive UI | ✅ | ❌ | ❌ |
| JSON response | ❌ | ✅ | ❌ |
| Visualizations | ✅ | ❌ | ✅ |

## 🔧 Configuration Files

| File | Purpose |
|------|---------|
| `requirements.txt` | Python package dependencies |
| `.gitignore` | Files to exclude from version control |
| `venv/` | Virtual environment (not tracked) |

## 📝 Documentation Files

| File | Content |
|------|---------|
| `README.md` | Complete documentation (detailed) |
| `QUICKSTART.md` | 5-minute setup guide (concise) |
| `PROJECT_STRUCTURE.md` | Architecture overview (this file) |

## 🎨 Generated Artifacts

| File | Generated By | Purpose |
|------|--------------|---------|
| `model.pkl` | train_and_save_model.py | Serialized model |
| `preprocessor.pkl` | train_and_save_model.py | Data transformer |
| `model_metadata.pkl` | train_and_save_model.py | Training stats |
| `feature_importance.png` | visuals.py | Feature chart |
| `class_distribution.png` | visuals.py | Data balance chart |
| `demo_*.png` | example_usage.py | Demo charts |

## 💡 Design Principles

1. **Modularity**: Each component is independent and reusable
2. **Separation of Concerns**: Training, serving, and visualization are separate
3. **Documentation First**: Multiple levels of documentation
4. **User-Friendly**: Quick start scripts and clear instructions
5. **Best Practices**: Virtual environments, requirements.txt, .gitignore
6. **Production-Ready**: Error handling, validation, logging

## 🎓 Learning Path

**Beginner:**
1. Run `train_and_save_model.py`
2. Try `dashboard_app.py`
3. Explore UI features

**Intermediate:**
1. Run `api_server.py`
2. Test with `test_api.py`
3. Review `example_usage.py`

**Advanced:**
1. Modify model in `train_and_save_model.py`
2. Customize dashboard in `dashboard_app.py`
3. Extend API in `api_server.py`
4. Create new visualizations in `visuals.py`

## 📊 Size Estimates

| Component | Files | Lines of Code |
|-----------|-------|---------------|
| ML Training | 1 | ~140 |
| Visualization | 1 | ~280 |
| Dashboard | 1 | ~480 |
| API | 1 | ~420 |
| Testing | 2 | ~680 |
| Documentation | 4 | ~1,000 |
| **Total** | **10** | **~3,000** |

---

**Last Updated:** October 2025  
**Version:** 1.0.0  
**Maintainer:** Portfolio Project

