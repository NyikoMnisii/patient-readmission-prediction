# 🎯 Commands Cheat Sheet

Quick reference for all commands in this project.

## 🚀 Setup (One-Time)

```powershell
# Create virtual environment
python -m venv venv

# Activate (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (Command Prompt)
.\venv\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt

# Train model (REQUIRED FIRST TIME)
python train_and_save_model.py
```

## 🎮 Running Applications

### Dashboard (Streamlit)
```powershell
# Method 1: Direct command
streamlit run dashboard_app.py

# Method 2: Batch file
.\run_dashboard.bat

# Opens browser at: http://localhost:8501
```

### API Server (Flask)
```powershell
# Method 1: Direct command
python api_server.py

# Method 2: Batch file
.\run_api.bat

# Runs at: http://127.0.0.1:5000
```

## 🧪 Testing & Examples

```powershell
# Test API (comprehensive suite)
python test_api.py

# Run usage examples
python example_usage.py

# Generate visualizations
python visuals.py
```

## 🔧 Development Commands

```powershell
# Check Python version
python --version

# List installed packages
pip list

# Update a package
pip install --upgrade packagename

# Deactivate virtual environment
deactivate

# Re-train model with new data
python train_and_save_model.py
```

## 🌐 API Testing Commands

### Using cURL
```bash
# Health check
curl http://127.0.0.1:5000/health

# Model info
curl http://127.0.0.1:5000/model-info

# Example payload
curl http://127.0.0.1:5000/example

# Make prediction
curl -X POST http://127.0.0.1:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"age\": 65, \"gender\": \"M\", \"num_procedures\": 3, \"days_in_hospital\": 5, \"comorbidity_score\": 3.5, \"primary_diagnosis\": \"Circulatory\", \"discharge_to\": \"Home\"}"
```

### Using PowerShell
```powershell
# Make prediction
$patient = @{
    age = 65
    gender = "M"
    num_procedures = 3
    days_in_hospital = 5
    comorbidity_score = 3.5
    primary_diagnosis = "Circulatory"
    discharge_to = "Home"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:5000/predict" `
    -Method Post -Body $patient -ContentType "application/json"
```

### Using Python
```python
import requests

response = requests.post("http://127.0.0.1:5000/predict", json={
    "age": 65,
    "gender": "M",
    "num_procedures": 3,
    "days_in_hospital": 5,
    "comorbidity_score": 3.5,
    "primary_diagnosis": "Circulatory",
    "discharge_to": "Home"
})

print(response.json())
```

## 📊 Visualization Commands

```powershell
# Generate all default visualizations
python visuals.py

# Run example with custom charts
python example_usage.py

# Output files:
# - feature_importance.png
# - class_distribution.png
# - demo_feature_importance.png
# - demo_prediction_confidence.png
```

## 🔍 Debugging Commands

```powershell
# Check if model files exist
dir *.pkl

# View Python file
type dashboard_app.py

# Check port usage (if port conflicts)
netstat -ano | findstr :5000
netstat -ano | findstr :8501

# Kill process on port (if needed)
# Find PID from netstat, then:
taskkill /PID <PID> /F
```

## 📦 Package Management

```powershell
# Save current dependencies
pip freeze > requirements.txt

# Install from requirements
pip install -r requirements.txt

# Upgrade all packages (careful!)
pip list --outdated
pip install --upgrade <package>
```

## 🎨 Streamlit Specific

```powershell
# Run on different port
streamlit run dashboard_app.py --server.port 8502

# Run without opening browser
streamlit run dashboard_app.py --server.headless true

# Clear Streamlit cache
# In dashboard, press 'C' or click menu -> Clear cache
```

## 🌍 Flask Specific

```powershell
# Run on different port
# Edit api_server.py: app.run(port=5001)

# Run without debug mode
# Edit api_server.py: app.run(debug=False)

# Run on all interfaces (accessible from network)
# Edit api_server.py: app.run(host='0.0.0.0')
```

## 📝 Jupyter/IPython (Optional)

```powershell
# Install Jupyter
pip install jupyter

# Launch Jupyter
jupyter notebook

# Launch Jupyter Lab
jupyter lab
```

## 🐛 Common Fixes

```powershell
# Fix: ModuleNotFoundError
pip install -r requirements.txt

# Fix: Model files not found
python train_and_save_model.py

# Fix: Port already in use
# Change port in code or kill the process

# Fix: Virtual environment not activating
# Ensure PowerShell execution policy allows scripts:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Fix: Streamlit not opening browser
# Manually open: http://localhost:8501

# Fix: API connection refused
# Ensure api_server.py is running
```

## 🚀 Quick Workflow

### Typical Usage Session
```powershell
# 1. Activate environment
.\venv\Scripts\Activate.ps1

# 2. Start API (Terminal 1)
python api_server.py

# 3. Start Dashboard (Terminal 2)
streamlit run dashboard_app.py

# 4. Test API (Terminal 3)
python test_api.py

# Done! Use the applications
```

### Demo Preparation
```powershell
# 1. Train model
python train_and_save_model.py

# 2. Generate visualizations
python visuals.py

# 3. Test everything
python test_api.py
python example_usage.py

# 4. Launch dashboard
streamlit run dashboard_app.py

# Ready to present! 🎉
```

## 📚 Documentation Access

```powershell
# View README in browser (if Markdown viewer installed)
start README.md

# View quick start
type QUICKSTART.md

# View this cheat sheet
type COMMANDS_CHEATSHEET.md

# View getting started
type GETTING_STARTED.txt
```

## 🎓 Learning Path Commands

### Beginner
```powershell
python train_and_save_model.py
streamlit run dashboard_app.py
# Explore the UI
```

### Intermediate
```powershell
python api_server.py
python test_api.py
python example_usage.py
```

### Advanced
```powershell
# Modify train_and_save_model.py
# Test changes
python train_and_save_model.py
streamlit run dashboard_app.py
python test_api.py
```

---

## 💡 Pro Tips

1. **Keep multiple terminals open** for simultaneous API and dashboard
2. **Use batch files** for quick launching: `.\run_dashboard.bat`
3. **Bookmark** `localhost:8501` and `127.0.0.1:5000` in browser
4. **Use Ctrl+C** to stop running servers
5. **Check logs** in terminal if something doesn't work
6. **Re-train model** if you modify training data

---

**Quick Access URLs:**
- Dashboard: http://localhost:8501
- API: http://127.0.0.1:5000
- API Docs: http://127.0.0.1:5000/

**Support Files:**
- Full docs: `README.md`
- Quick start: `QUICKSTART.md`
- Structure: `PROJECT_STRUCTURE.md`
- Help: `GETTING_STARTED.txt`

