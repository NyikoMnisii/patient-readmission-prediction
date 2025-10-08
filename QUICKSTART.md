# 🚀 Quick Start Guide

Get up and running with the Hospital Readmission Predictor in 5 minutes!

## ⚡ Fast Setup (Windows)

### Step 1: Install Dependencies

Open PowerShell in PyCharm or your terminal:

```powershell
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install packages
pip install -r requirements.txt
```

### Step 2: Train the Model

```powershell
python train_and_save_model.py
```

⏱️ This takes about 1-2 minutes and creates:
- `model.pkl`
- `preprocessor.pkl`
- `model_metadata.pkl`

### Step 3: Launch the Dashboard

**Option A: Using batch file (easiest)**
```powershell
.\run_dashboard.bat
```

**Option B: Direct command**
```powershell
streamlit run dashboard_app.py
```

The dashboard opens automatically in your browser at `http://localhost:8501` 🎉

### Step 4: Try the API (Optional)

**In a new terminal:**

**Option A: Using batch file**
```powershell
.\run_api.bat
```

**Option B: Direct command**
```powershell
python api_server.py
```

The API runs at `http://127.0.0.1:5000`

**Test the API:**
```powershell
python test_api.py
```

## 📱 Using the Dashboard

1. **Enter Patient Info** (left sidebar):
   - Age: 18-100
   - Gender: M or F
   - Number of procedures
   - Days in hospital
   - Comorbidity score
   - Primary diagnosis
   - Discharge destination

2. **Click "Predict Readmission Risk"**

3. **View Results**:
   - Risk level (High/Low)
   - Confidence scores
   - Recommendations
   - Patient summary

4. **Explore Tabs**:
   - 🎯 Prediction - Make predictions
   - 📊 Model Insights - Feature importance
   - 📈 Data Analysis - Training data stats
   - ℹ️ About - Documentation

## 🔌 Using the API

### Test with cURL:

```bash
curl -X POST http://127.0.0.1:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"age\": 65, \"gender\": \"M\", \"num_procedures\": 3, \"days_in_hospital\": 5, \"comorbidity_score\": 3.5, \"primary_diagnosis\": \"Circulatory\", \"discharge_to\": \"Home\"}"
```

### Test with Python:

```python
import requests

patient = {
    "age": 65,
    "gender": "M",
    "num_procedures": 3,
    "days_in_hospital": 5,
    "comorbidity_score": 3.5,
    "primary_diagnosis": "Circulatory",
    "discharge_to": "Home"
}

response = requests.post("http://127.0.0.1:5000/predict", json=patient)
result = response.json()

print(f"Risk: {result['risk_level']}")
print(f"Confidence: {result['confidence']:.1%}")
```

## 🎨 Generate Visualizations

```powershell
python visuals.py
```

Creates:
- `feature_importance.png`
- `class_distribution.png`

## ❓ Troubleshooting

### "Model files not found"
➡️ Run `python train_and_save_model.py` first

### "Module not found"
➡️ Install dependencies: `pip install -r requirements.txt`

### "Port already in use"
➡️ Change port in `api_server.py`: `app.run(port=5001)`

### Streamlit not opening
➡️ Manually open: `http://localhost:8501`

### Virtual environment issues
```powershell
# Deactivate
deactivate

# Recreate
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 📊 Example Workflows

### Workflow 1: Demo Presentation
1. Train model (`train_and_save_model.py`)
2. Launch dashboard (`run_dashboard.bat`)
3. Demo live predictions with different patient profiles
4. Show feature importance tab
5. Explain data augmentation in analysis tab

### Workflow 2: API Integration
1. Train model
2. Start API server (`run_api.bat`)
3. Run test suite (`test_api.py`)
4. Integrate into your application

### Workflow 3: Research/Analysis
1. Train model
2. Generate visualizations (`visuals.py`)
3. Analyze feature importance
4. Review training metrics
5. Export results for report

## 🎯 Next Steps

- ✅ Customize the dashboard styling
- ✅ Add more patient scenarios
- ✅ Integrate with your healthcare system
- ✅ Export predictions to CSV
- ✅ Add SHAP explanations (advanced)
- ✅ Deploy to cloud (Heroku, AWS, Azure)

## 📚 Documentation

- Full docs: See `README.md`
- API reference: Visit `http://127.0.0.1:5000/` when server is running
- Code examples: Check `test_api.py`

## 💡 Tips

1. **Keep API and Dashboard running simultaneously** - Use separate terminals
2. **Bookmark** `http://localhost:8501` for quick dashboard access
3. **Use batch files** for one-click launching on Windows
4. **Check logs** if predictions seem unexpected
5. **Modify patient data** to test edge cases

---

**Need help?** Check the main `README.md` for detailed documentation.

**Ready to impress?** Your project now has:
- ✅ Trained ML model
- ✅ Interactive web dashboard
- ✅ REST API
- ✅ Beautiful visualizations
- ✅ Complete documentation
- ✅ Testing suite

🎉 **You're all set!** Time to showcase your work!

