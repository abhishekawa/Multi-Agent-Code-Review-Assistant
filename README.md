# Multi-Agent Code Review Assistant

A beginner-friendly yet professional **Multi-Agent AI Code Review Assistant** built with **Python**, **Streamlit**, **Google Gemini API / Groq API**, **Python AST**, **Pylint**, **Flake8**, **Bandit**, **ReportLab**, and **SQLite**.

## Features

Six independent AI agents collaborate in sequence to review Python source code:

1. **Code Submission Agent** — Accepts pasted or uploaded code, detects language, validates file size/encoding, and extracts AST metadata.
2. **Code Error Detection Agent** — Detects syntax errors, undefined variables, unreachable code, zero division, mutable default arguments, infinite loops, and logical bugs using Python AST + optional AI analysis.
3. **Code Quality Agent** — Runs naming, docstring, indentation, duplicate-code, **Flake8**, **Pylint**, and **Bandit** security checks (plus supplemental AST security rules for hardcoded secrets, SQL injection, `eval`/`exec`, `pickle`, `os.system`, and weak hashes).
4. **Code Improvement Agent** — Generates an improved version of the submitted code while preserving intent, shows original vs improved code side-by-side with unified diff, and explains changes.
5. **Test Case Generation Agent** — Produces normal, boundary, and invalid-input test cases plus a downloadable `pytest` starter file. **Never executes untrusted user code on the server.**
6. **Report Generation Agent** — Consolidates all agent findings, calculates weighted quality/security/error scores, and exports downloadable **PDF** and **TXT** reports.

### Additional Highlights
- Modern Streamlit SaaS dashboard with 9 dedicated sections.
- Automatic graceful fallback to **local static analysis** whenever an AI API key is absent, invalid, or rate-limited.
- SQLite review history persistence (`database/review_history.db`, gitignored).
- Three built-in sample programs (`correct_code.py`, `buggy_code.py`, `security_issue.py`).
- Full automated `pytest` suite covering all six agents.

## Technology Stack

- **Frontend:** Streamlit
- **AI Providers (Free Tier Supported):** Google Gemini API (`google-genai`) or Groq API (`groq`)
- **Static Analysis:** Python `ast`, Pylint, Flake8, Bandit
- **Reports:** ReportLab (PDF), Plain Text (TXT)
- **Database:** SQLite (`sqlite3`)
- **Testing:** Pytest

## Project Structure

```text
Multi-Agent-Code-Review-Assistant/
├── .streamlit/
│   └── config.toml
├── agents/
│   ├── __init__.py
│   ├── submission_agent.py
│   ├── error_detection_agent.py
│   ├── code_quality_agent.py
│   ├── code_improvement_agent.py
│   ├── test_case_agent.py
│   └── report_agent.py
├── utils/
│   ├── __init__.py
│   ├── ai_client.py
│   ├── code_analyzer.py
│   ├── file_handler.py
│   └── report_generator.py
├── database/
│   ├── __init__.py
│   └── db_manager.py
├── sample_codes/
│   ├── correct_code.py
│   ├── buggy_code.py
│   └── security_issue.py
├── reports/
│   └── .gitkeep
├── tests/
│   └── test_agents.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation (Windows)

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/Multi-Agent-Code-Review-Assistant.git
cd Multi-Agent-Code-Review-Assistant

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

## API Key Configuration (Optional but Recommended)

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add **either** a free Google Gemini API key or a Groq API key:

```env
AI_PROVIDER=auto
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

# Optional alternative:
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

> **Security Note:** `.env` and `.streamlit/secrets.toml` are excluded by `.gitignore`. Never commit API keys to GitHub.

If no API key is configured, the app automatically runs in **Offline (Static Analysis)** mode.

## Running Locally

```powershell
streamlit run app.py
```

Open the URL printed in the terminal (usually `http://localhost:8501`).

## Running Automated Tests

```powershell
pytest -v
```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (confirm `.env` is **not** committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** and select this repository, branch `main`, and main file path `app.py`.
4. Open **Advanced settings → Secrets** and paste your keys in TOML format:
   ```toml
   AI_PROVIDER = "auto"
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
5. Click **Deploy!** and verify all pages load and PDF/TXT downloads work.

## Security Policy

Untrusted user-submitted Python code is **never executed directly** on the host or cloud server. Static analysis tools (`ast`, `flake8`, `pylint`, `bandit`) only inspect source files without running them. Test cases are generated statically along with a downloadable `pytest` script you can run safely on your own machine.

## Troubleshooting

- **`streamlit` not recognized:** Ensure the virtual environment is activated (`.\.venv\Scripts\Activate.ps1`) or run `.\.venv\Scripts\python.exe -m streamlit run app.py`.
- **PowerShell script execution policy error:** Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.
- **AI API rate limit / invalid key warning:** Check your key in `.env` (or Streamlit Cloud Secrets). Static analysis will still complete normally.
- **Port 8501 already in use:** Run `streamlit run app.py --server.port 8502`.
