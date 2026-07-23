# AI Job Hunter

A LangGraph-based multi-agent system that automates the job application process. It scrapes job postings, analyzes how well you fit the role, tailors your CV, and writes a personalized cover letter — all powered by LLMs via OpenRouter.

## Architecture

```
                    ┌─────────────────┐
                    │   User Input    │
                    │   (job URL)     │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │   Job Scraper   │
                    │   Agent         │
                    │ httpx + BS4     │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Fit Analyzer   │
                    │   Agent         │
                    │   LLM (1-10)    │
                    └────────┬────────┘
                             │
                     fit_score < 5?
                    ┌────────┴────────┐
                    │                 │
                   YES               NO
                    │                 │
                    ▼                 ▼
                 ┌──────┐    ┌─────────────────┐
                 │ END  │    │   CV Tailor     │
                 └──────┘    │   Agent         │
                             │   LLM           │
                             └────────┬────────┘
                                      │
                                      ▼
                             ┌─────────────────┐
                             │ Cover Letter    │
                             │   Writer Agent  │
                             │   LLM           │
                             └────────┬────────┘
                                      │
                                      ▼
                               ┌────────────┐
                               │    END     │
                               └────────────┘
```

## Agents

### 1. Job Scraper (`agents/job_scraper.py`)
Fetches the job posting from the provided URL using `httpx` and parses it with `BeautifulSoup`. Extracts the job title, company, description, and requirements into structured data.

### 2. Fit Analyzer (`agents/fit_analyzer.py`)
Takes the job description and the candidate profile, then uses an LLM to score the fit on a scale of 1–10 with detailed reasoning. If the score is below 5, the pipeline short-circuits to skip CV and cover letter generation.

### 3. CV Tailor (`agents/cv_tailor.py`)
Uses the LLM to reframe and reorganize the candidate's CV, highlighting the experience and skills most relevant to the specific job. Does not invent new experience.

### 4. Cover Letter Writer (`agents/cover_letter.py`)
Drafts a compelling, personalized cover letter (250–350 words) based on the job description, tailored CV, and fit analysis.

## Installation

```bash
# Clone the repo
git clone https://github.com/gozuray/ai-job-hunter.git
cd ai-job-hunter

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install Playwright browsers (optional, for JS-heavy pages)
playwright install chromium

# Configure environment
cp .env.example .env
# Edit .env and add your OpenRouter API key
```

## Usage

```bash
python main.py --url "https://www.linkedin.com/jobs/view/1234567890/"
```

With a custom profile:

```bash
python main.py --url "https://jobs.example.com/123" --profile my_profile.json
```

## Configuration

| Variable | Description | Default |
|---|---|---|
| `OPENROUTER_API_KEY` | Your OpenRouter API key | Required |
| `OPENROUTER_MODEL` | LLM model to use | `meta-llama/llama-3.1-8b-instruct:free` |
| `LINKEDIN_EMAIL` | LinkedIn email (for authenticated scraping) | Optional |
| `LINKEDIN_PASSWORD` | LinkedIn password | Optional |

## Project Structure

```
ai-job-hunter/
├── main.py                  # Graph orchestration & CLI
├── profile.json             # Candidate profile (Ray's data)
├── requirements.txt         # Python dependencies
├── .env.example             # Environment template
├── .gitignore
├── README.md
└── agents/
    ├── __init__.py
    ├── job_scraper.py       # Scraping agent
    ├── fit_analyzer.py      # Fit scoring agent
    ├── cv_tailor.py         # CV tailoring agent
    └── cover_letter.py      # Cover letter agent
```

## Tech Stack

- **LangGraph** — multi-agent graph orchestration
- **LangChain** — LLM abstraction layer
- **OpenRouter** — LLM API provider (free models available)
- **BeautifulSoup4** — HTML parsing
- **Playwright** — optional JS rendering fallback
- **Pydantic** — data validation

## License

MIT

---

**Author:** Ray Peratta — [github.com/gozuray](https://github.com/gozuray)
