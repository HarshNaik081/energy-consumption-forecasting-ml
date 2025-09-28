# Energy Consumption Forecasting (Hourly)

This project builds an **hourly energy forecasting pipeline** on synthetic data (2021–2023).  
Two models are implemented:
- **RandomForest baseline** (fast, interpretable)  
- **Prophet** (optional, requires prophet installed)

## How to Run
1. Create virtual environment & install requirements:
```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements_rf.txt
