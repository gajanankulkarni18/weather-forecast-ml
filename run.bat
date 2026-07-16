@echo off
REM run.bat -- Windows equivalent of the Makefile.
REM Usage: run.bat <command>   e.g.  run.bat train
REM WHY THIS EXISTS: `make` isn't available on a stock Windows cmd.exe
REM install, so contributors on Windows get the same one-word commands
REM as the Makefile without needing to install make/WSL/Git Bash.

if "%1"=="install" (
    pip install -r requirements.txt
    goto :eof
)
if "%1"=="data" (
    python -m src.data.fetch_data
    if errorlevel 1 python -m src.data.generate_synthetic
    goto :eof
)
if "%1"=="data-synthetic" (
    python -m src.data.generate_synthetic
    goto :eof
)
if "%1"=="train" (
    python -m src.models.train
    goto :eof
)
if "%1"=="fine-tune" (
    python -m src.models.fine_tune
    goto :eof
)
if "%1"=="serve" (
    uvicorn src.serving.app:app --reload --port 8000
    goto :eof
)
if "%1"=="playground" (
    streamlit run src/playground/app.py
    goto :eof
)
if "%1"=="test" (
    pytest tests/ -v
    goto :eof
)
if "%1"=="lint" (
    ruff check src tests
    black --check src tests
    goto :eof
)
if "%1"=="format" (
    ruff check --fix src tests
    black src tests
    goto :eof
)
if "%1"=="docker-build" (
    docker build -t weather-forecast-ml-api:local -f Dockerfile .
    docker build -t weather-forecast-ml-playground:local -f Dockerfile.playground .
    goto :eof
)
if "%1"=="docker-up" (
    docker compose up --build
    goto :eof
)

echo Unknown command: %1
echo Available: install, data, data-synthetic, train, fine-tune, serve, playground, test, lint, format, docker-build, docker-up
