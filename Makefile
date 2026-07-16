.PHONY: install data train fine-tune serve playground test lint format docker-build docker-up k8s-deploy clean

install:
	pip install -r requirements.txt

data:
	python -m src.data.fetch_data || python -m src.data.generate_synthetic

data-synthetic:
	python -m src.data.generate_synthetic

train:
	python -m src.models.train

fine-tune:
	python -m src.models.fine_tune

serve:
	uvicorn src.serving.app:app --reload --port 8000

playground:
	streamlit run src/playground/app.py

test:
	pytest tests/ -v

lint:
	ruff check src tests
	black --check src tests

format:
	ruff check --fix src tests
	black src tests

docker-build:
	docker build -t weather-forecast-ml-api:local -f Dockerfile .
	docker build -t weather-forecast-ml-playground:local -f Dockerfile.playground .

docker-up:
	docker compose up --build

k8s-deploy:
	kubectl apply -f k8s/namespace.yaml
	kubectl apply -f k8s/

clean:
	rm -rf mlruns/* models/*.joblib data/*.csv __pycache__ .pytest_cache
