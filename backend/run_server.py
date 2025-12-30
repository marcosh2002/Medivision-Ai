#!/usr/bin/env python
"""
FastAPI Uvicorn Launcher
Starts the FastAPI server with proper paths
"""

import os
import sys
import uvicorn

# Change to backend directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=5000,
        reload=True,
        log_level="info",
        access_log=True
    )
