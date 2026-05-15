"""
MODULE 10: Dashboard & API
============================
Streamlit real-time dashboard and FastAPI REST backend
for crowd intelligence visualization and control.
"""

from .api_server import create_api_app

__all__ = ["create_api_app"]
