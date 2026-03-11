# AI Property Risk & Future Growth Analyzer

This project is a comprehensive decision support system for Indian real estate investors, featuring multiple machine learning modules and a high-aesthetic dashboard.

## 📂 Project Structure

- **`premium_edition/`**: The Ultra-Modern Streamlit interface (Glassmorphism, 3D Maps).
- **`standard_edition/`**: The original professional Streamlit dashboard.
- **`backend_api/`**: FastAPI backend and React-based web interface.
- **`data/`, `models/`, `utils/`**: Core AI logic and shared modules.

## 🚀 Getting Started

### 1. Setup Environment
Once you have moved this folder to your Desktop, open a terminal (PowerShell or CMD) inside the `myproject` folder and run:

```powershell
# Create a new virtual environment
python -m venv .venv

# Activate it
# PowerShell:
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Applications

| Edition | Command |
| :--- | :--- |
| **Premium Streamlit** | `python premium_edition/run_premium.py` |
| **Standard Streamlit** | `python standard_edition/run_app.py` |
| **Backend API** | `python backend_api/server.py` |

---

## 🛠️ Key Features
- **Random Forest Regressor**: Market value prediction.
- **Logistic Regression**: Flood risk probability.
- **Polynomial Regression**: 5-Year price forecasting.
- **Interactive Map**: 3D Visualization of property scores.
- **Custom Weighing**: Adjust AI score factors in real-time.

---
**Developed by Antigravity AI**
