"""
MODULE 7: Predictive Risk Field Engine
========================================
Computes composite risk scores using the formula:
R(x,y,t) = αD + βV⁻¹ + γC + δσθ
"""

from .risk_engine import RiskFieldEngine

__all__ = ["RiskFieldEngine"]
