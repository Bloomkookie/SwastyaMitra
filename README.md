# 🧠 Self-Supervised Crowd Density Segmentation & Predictive Risk Intelligence System

A production-grade, modular pipeline for real-time crowd density analysis, risk prediction, and emergency alerting — powered by self-supervised learning (DINOv2), multi-modal feature fusion, and spatio-temporal graph neural networks.

---

## 🏗️ Architecture

```
┌───────────┐   ┌──────────────┐   ┌───────────┐   ┌──────────────────┐
│ Ingestion │──▶│Preprocessing │──▶│ SSL(DINO) │──▶│Feature Extraction│
│ M1        │   │ M2           │   │ M3        │   │ YOLO+CSRNet+Flow │
└───────────┘   └──────────────┘   └───────────┘   │ M4               │
                                                     └────────┬─────────┘
                                                              │
┌───────────┐   ┌──────────────┐   ┌───────────┐   ┌─────────▼────────┐
│ Dashboard │◀──│   Alerts     │◀──│ Prediction│◀──│  Risk Engine     │
│ M10       │   │ M9           │   │ M8        │   │  R=αD+βV⁻¹+γC+δσθ│
└───────────┘   └──────────────┘   └───────────┘   │  M7              │
                                                     └──────────────────┘
```

## ⚡ Quick Start

```bash
# Clone
git clone <repo-url> && cd unsup

# Install dependencies
pip install -r requirements.txt

# Run demo (no camera needed)
python main.py --demo

# Run with API server
python main.py --demo --api --api-port 8000

# Launch dashboard
streamlit run dashboard/streamlit_app.py
```

## 🐳 Docker

```bash
# Full stack (pipeline + Redis + Postgres + Kafka + Prometheus + Grafana)
docker-compose up -d

# Pipeline only
docker build -t crowd-intel . && docker run -p 8000:8000 crowd-intel
```

## 📦 Module Overview

| # | Module | Purpose | Key Tech |
|---|--------|---------|----------|
| 1 | **Ingestion** | Multi-source video capture | OpenCV, RTSP, Kafka |
| 2 | **Preprocessing** | Frame enhancement & sampling | CLAHE, MOG2, adaptive |
| 3 | **SSL** | Self-supervised scene encoding | DINOv2, FAISS |
| 4 | **Feature Extraction** | Multi-modal detection | YOLOv8, CSRNet, RAFT |
| 5 | **Graph Modeling** | Spatial relationship modeling | GAT, GCN, PyTorch |
| 6 | **Feature Fusion** | Cross-modal attention fusion | Multi-head attention |
| 7 | **Risk Engine** | Composite risk computation | R(x,y,t) formula |
| 8 | **Prediction** | Temporal forecasting | ConvLSTM |
| 9 | **Alerts** | Multi-tier escalation | Email, SMS, Siren |
| 10 | **Dashboard** | Real-time visualization | Streamlit, FastAPI |

## 🧪 Testing

```bash
# Run all tests
pytest

# Specific module
pytest tests/test_risk_engine.py -v
```

## 📐 Risk Formula

```
R(x, y, t) = α·D + β·V⁻¹ + γ·C + δ·σθ
```

| Symbol | Meaning | Default Weight |
|--------|---------|---------------|
| D | Normalized crowd density | α = 0.35 |
| V⁻¹ | Inverse velocity (stagnation) | β = 0.25 |
| C | Compression (density gradient) | γ = 0.25 |
| σθ | Direction variance (turbulence) | δ = 0.15 |

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System health check |
| GET | `/api/v1/risk` | Current risk assessment |
| GET | `/api/v1/risk/heatmap` | Risk field data |
| GET | `/api/v1/risk/components` | D, V⁻¹, C, σθ breakdown |
| GET | `/api/v1/prediction` | Temporal forecast |
| GET | `/api/v1/alerts` | Active alerts |
| POST | `/api/v1/alerts/{id}/acknowledge` | Acknowledge alert |

## ⚙️ Configuration

All parameters are in `configs/default.yaml`. Environment variables use `${VAR}` syntax and are auto-resolved.

```bash
cp .env.example .env
# Edit .env with your credentials
```

## 📁 Project Structure

```
unsup/
├── main.py                 # Pipeline orchestrator
├── configs/                # YAML config + loader
├── ingestion/              # M1: Video sources
├── preprocessing/          # M2: Frame processing
├── ssl_module/             # M3: DINOv2 + FAISS
├── feature_extraction/     # M4: YOLO + CSRNet + Flow
├── graph_model/            # M5: Graph builder + GNN
├── fusion/                 # M6: Multi-modal fusion
├── risk_engine/            # M7: Risk field engine
├── prediction/             # M8: ConvLSTM forecaster
├── alerts/                 # M9: Alert engine
├── dashboard/              # M10: Streamlit + FastAPI
├── database/               # PostgreSQL integration
├── monitoring/             # Prometheus metrics
├── utils/                  # Shared utilities
├── tests/                  # Test suite
├── Dockerfile              # Container build
├── docker-compose.yml      # Full stack deploy
└── requirements.txt        # Dependencies
```

## 📄 License

MIT
