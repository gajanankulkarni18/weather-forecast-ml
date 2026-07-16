# 🌦️ weather-forecast-ml

A **production-grade, end-to-end ML platform** that predicts next-day maximum
temperature for any city, built entirely with **open-source tooling**.
It is deliberately structured the way a Staff Engineer would structure a
real ML platform at a MAANG-style company: clean separation of concerns,
reproducible pipelines, containerized services, orchestrated deployment,
and automated CI/CD — but using a *simple, explainable* model so you can
actually read and reason about every line.

> Swap the data source / target column and this same skeleton becomes a
> churn predictor, fraud detector, demand forecaster, etc. The use case
> (weather) was chosen because the data is free, no API key required, and
> the problem (regression on tabular + time features) is easy to reason
> about — but the **architecture is the point**, not the weather.

---

## 1. Why this architecture (Staff-Eng framing)

A Staff Engineer designing an ML system thinks in **layers**, each
independently testable, replaceable, and deployable:

```
┌─────────────────────────────────────────────────────────────────┐
│  1. Data Layer        →  src/data/          (ingestion, versioning)│
│  2. Feature Layer      →  src/features/       (deterministic, testable)│
│  3. Training Layer      →  src/models/train.py + MLflow tracking   │
│  4. Fine-Tuning Layer  →  src/models/fine_tune.py + Optuna         │
│  5. Serving Layer       →  src/serving/app.py   (FastAPI + Docker)  │
│  6. Playground Layer   →  src/playground/app.py (Streamlit)        │
│  7. Orchestration        →  Kubernetes manifests (k8s/)             │
│  8. Automation            →  GitHub Actions CI/CD                    │
└─────────────────────────────────────────────────────────────────┘
```

Every layer is independently testable and has **one job**. This is the
same "narrow interfaces, wide capability" principle used in large-scale
ML platforms (Uber Michelangelo, Netflix Metaflow, Google TFX).

---

## 2. Tooling choices — what, why, pros/cons

| Concern | Tool chosen | Why (open-source, mature) | Pros | Cons |
|---|---|---|---|---|
| Data source | **Open-Meteo API** (free, no key) | Truly open, no rate-limit wall, historical archive | Zero-cost, reproducible | Only weather-domain; you must swap for your own domain data |
| Data versioning | Plain **CSV + git-lfs pattern** (DVC-ready) | Simplest thing that works; DVC hooks are stubbed | Easy to understand | Not as robust as full DVC/Feast for huge datasets |
| Feature engineering | Pure **pandas** functions | Deterministic, unit-testable, no hidden state | Easy to test, fast | Doesn't scale to Spark-size data (swap for PySpark if needed) |
| Baseline model | **scikit-learn RandomForestRegressor** | Industry standard baseline, interpretable, no GPU needed | Fast to train, robust to outliers, feature importances free | Can't capture very complex non-linearities as well as boosting |
| Advanced/fine-tuned model | **XGBoost** | De-facto open-source SOTA for tabular data | Usually beats RF on tabular data, handles missing values | More hyperparameters to tune, slightly less interpretable |
| Hyperparameter tuning | **Optuna** | Bayesian search, open source, pruning support | Much faster convergence than grid search | Extra dependency, needs more CPU for many trials |
| Experiment tracking / model registry | **MLflow** | Open-source standard, self-hostable | Full experiment lineage, model versioning, easy rollback | You must self-host the tracking server (included via docker-compose) |
| Serving API | **FastAPI** | Async, auto OpenAPI docs, type-validated (Pydantic) | Fast, self-documenting (`/docs`), production-battle-tested | None significant for this scale |
| Interactive playground | **Streamlit** | Fastest way to build a data-science UI | Anyone can demo the model in 1 click | Not meant for heavy concurrent traffic (that's what the API is for) |
| Containerization | **Docker** (multi-stage builds) | Standard, reproducible runtime | Small final images, identical dev/prod parity | Extra build step |
| Orchestration | **Kubernetes** (manifests, HPA, Ingress) | Industry standard for production ML serving | Auto-scaling, self-healing, rolling deploys | Operational overhead (mitigated below with kind/minikube instructions) |
| CI/CD | **GitHub Actions** | Free for public repos, native to GitHub | Lint → test → build → push → deploy, all in one YAML | Vendor-tied to GitHub (but workflow syntax is portable-ish) |
| Monitoring | **Prometheus + `prometheus-fastapi-instrumentator`** | Open-source metrics standard | Free `/metrics` endpoint, Grafana-ready | You must run your own Prometheus/Grafana stack (compose file provided) |
| Testing | **pytest** | Standard Python testing | Simple, huge ecosystem | n/a |
| Linting/formatting | **ruff + black + pre-commit** | Fast, modern, single-binary linter | Catches bugs before CI | n/a |

---

## 3. Repository layout

```
weather-forecast-ml/
├── src/
│   ├── data/
│   │   ├── fetch_data.py          # pulls real historical weather (Open-Meteo)
│   │   └── generate_synthetic.py  # offline fallback dataset (no internet needed)
│   ├── features/
│   │   └── build_features.py      # deterministic feature engineering
│   ├── models/
│   │   ├── train.py               # baseline RandomForest + MLflow logging
│   │   ├── fine_tune.py           # Optuna-tuned XGBoost, registered as v2
│   │   └── predict.py             # shared inference helper
│   ├── serving/
│   │   └── app.py                 # FastAPI inference service
│   └── playground/
│       └── app.py                 # Streamlit interactive demo
├── tests/
│   ├── test_features.py
│   ├── test_train.py
│   └── test_api.py
├── k8s/
│   ├── namespace.yaml
│   ├── configmap.yaml
│   ├── deployment-api.yaml
│   ├── service-api.yaml
│   ├── hpa.yaml
│   ├── deployment-playground.yaml
│   ├── service-playground.yaml
│   └── ingress.yaml
├── .github/workflows/ci-cd.yaml
├── Dockerfile                     # API image
├── Dockerfile.playground          # Streamlit image
├── docker-compose.yml             # local dev: api + playground + mlflow + prometheus
├── Makefile
├── requirements.txt
├── pyproject.toml
├── .pre-commit-config.yaml
└── .gitignore
```

---

## 4. Quickstart (local, on your HP OMEN/OmniBook — no GPU required)

```bash
git clone <your-repo-url> && cd weather-forecast-ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Get data (falls back to synthetic if you're offline)
python -m src.data.fetch_data || python -m src.data.generate_synthetic

# 2. Train baseline model (logs to local MLflow)
python -m src.models.train

# 3. Fine-tune with Optuna -> XGBoost v2
python -m src.models.fine_tune

# 4. Serve the model
uvicorn src.serving.app:app --reload --port 8000
# open http://localhost:8000/docs

# 5. Launch the playground
streamlit run src/playground/app.py
```

Or, the one-liner for everything (API + playground + MLflow UI + Prometheus):
```bash
docker compose up --build
# API:        http://localhost:8000/docs
# Playground: http://localhost:8501
# MLflow UI:  http://localhost:5000
# Prometheus: http://localhost:9090
```

---

## 5. Deploying to Kubernetes (kind/minikube or real cluster)

```bash
kind create cluster --name weather-ml   # or `minikube start`
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/                    # applies everything else
kubectl get pods -n weather-ml -w
kubectl port-forward -n weather-ml svc/weather-api 8000:80
```

This gives you: a `Deployment` with 2 replicas + rolling updates, a
`HorizontalPodAutoscaler` (scales 2→6 pods on CPU > 70%), a `Service`,
and an `Ingress` for routing `/api` and `/playground` under one host.

---

## 6. CI/CD pipeline (`.github/workflows/ci-cd.yaml`)

On every push to `main`:
1. **Lint** (ruff) + **format check** (black) + **unit tests** (pytest)
2. **Build** Docker images (API + playground), multi-stage, cached layers
3. **Push** to GitHub Container Registry (`ghcr.io`) — free, no extra account
4. **Deploy** — templated `kubectl apply` step (commented out by default;
   uncomment and add your cluster's kubeconfig secret to activate)

This mirrors a real staff-eng pipeline: nothing reaches a cluster without
passing lint + tests + a successful image build.

---

## 7. Fine-tuning explained

`src/models/fine_tune.py` demonstrates two production-relevant ideas:
- **Hyperparameter search with Optuna** (Bayesian optimization, prunes bad
  trials early — far cheaper than grid search).
- **Model registry promotion**: the tuned model is only registered as the
  new "Production" version in MLflow if it beats the current baseline on
  held-out RMSE — i.e., an automated **champion/challenger** gate, the
  same pattern used in real recommendation/ranking systems before a model
  is allowed to serve traffic.

---

## 8. Extra features included

- `/metrics` Prometheus endpoint on the API (request count, latency histogram)
- `/health` and `/ready` endpoints for Kubernetes liveness/readiness probes
- Input validation via Pydantic (rejects bad payloads with 422, not a 500)
- Model version returned in every prediction response (traceability)
- Pre-commit hooks so bad code never even reaches CI
- `Makefile` with `make train`, `make test`, `make serve`, `make docker-build`

## 9. What's intentionally left out (and why)

- **No GPU / deep learning** — tabular regression on ~2 features of
  weather data does not benefit from a neural net; a Staff Engineer's job
  is picking the *simplest model that meets the bar*, not the fanciest.
- **No managed cloud services** (SageMaker, Vertex AI) — you asked for
  100% open source; everything here runs on your own laptop or any
  Kubernetes cluster.
- **No feature store (Feast)** — would be the natural next step at higher
  scale; noted as a "Level 2" extension in section 10.

## 10. Natural next steps ("Level 2")

- Swap CSV storage for **DVC** + remote (S3/GCS) for full data versioning
- Add **Feast** feature store if you need online low-latency features
- Add **Evidently AI** for data/model drift monitoring in production
- Add **Argo CD** for GitOps-style continuous deployment instead of raw `kubectl apply`
- Add **Grafana** dashboards on top of the Prometheus metrics already exposed
