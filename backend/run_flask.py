#!/usr/bin/env python
"""Run the app with Flask development server instead of Uvicorn"""
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

# Suppress Flask warnings
import warnings
warnings.filterwarnings('ignore')

# Import the app
from app import app

if __name__ == "__main__":
    print("[INFO] Starting Flask development server...")
    print("[INFO] Server running at http://0.0.0.0:5000")
    print("[INFO] Press CTRL+C to stop")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False, threaded=True)
