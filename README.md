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

## Example run

*Representative example based on the included `profile.json` — actual output varies by model and posting.*

```bash
$ python main.py --url "https://www.linkedin.com/jobs/view/4128765309/"
# → AI Engineer @ Nexa Labs — Lisbon (Hybrid): build LLM-powered products,
#   multi-agent workflows, Python/FastAPI, LangChain/LangGraph.
```

**Fit analysis**

```
Score: 8/10
Reasoning: Strong overlap on Python (2.5+ yrs), LLM-assisted automation,
and data/AI operations at Accenture and Conectys. LangChain/FastAPI skills
map directly to the requirements. Slight gap: no explicit production
multi-agent deployment at scale listed on the profile.
```

**Tailored CV (excerpt)**

```
- Built Python automation tooling and LLM-assisted workflows at Accenture
  that accelerated repetitive classification and reporting, reducing
  handling time under tight SLA constraints.
```

**Cover letter (excerpt)**

> When I saw Nexa Labs is hiring an AI Engineer to ship LLM-powered
> products, it read like a description of the work I already love doing.
> At Accenture I build Python tooling and LLM-assisted workflows that turn
> high-volume, ambiguous classification work into fast, reliable
> decisions — and before that, at Conectys, I spent two years validating
> the training data that makes models trustworthy in the first place...

## Design decisions

- **LangGraph over a linear chain.** The pipeline isn't a straight pipe: the fit-analysis step is a decision point. LangGraph makes the state graph explicit — one `TypedDict` state object, typed nodes, and a conditional edge that routes to `END` or `cv_tailor`. Adding a node (e.g. "save results", "notify on Telegram") is a graph edit, not a rewrite of control flow.
- **The `fit_score < 5` gate is a cost/quality trade-off.** CV tailoring and cover-letter writing are the two most expensive LLM calls in the pipeline. Spending them on a role the candidate shouldn't apply to produces a worse artifact *and* wastes tokens, so the pipeline short-circuits early on bad fits. The threshold is a single readable constant in `should_continue_after_fit`.
- **OpenRouter free tier as the default model.** The default (`meta-llama/llama-3.1-8b-instruct:free`) makes a full run cost ~$0, which lowers the barrier for anyone cloning the repo. It's swappable via the `OPENROUTER_MODEL` env var — same code, better model, no refactor.
- **`profile.json` as the single source of candidate truth.** Every agent reads the same structured profile instead of re-parsing a PDF or relying on prompt memory. Updating your CV data means editing one JSON file, and it keeps the system honest: the CV tailor is instructed to reframe, never invent.
- **Separation of fetch and parse in the scraper.** `parse_job_html()` is a pure function over HTML, which makes the scraper testable offline against fixtures and keeps network I/O at the edges of the system.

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
├── conftest.py
├── agents/
    ├── __init__.py
    ├── job_scraper.py       # Scraping agent
    ├── fit_analyzer.py      # Fit scoring agent
    ├── cv_tailor.py         # CV tailoring agent
    └── cover_letter.py      # Cover letter agent
└── tests/                   # pytest suite (no API key or network needed)
    ├── fixtures/
    │   └── sample_job.html
    ├── test_job_scraper.py
    ├── test_fit_analyzer.py
    ├── test_cv_tailor_cover_letter.py
    └── test_main.py
```

## Running tests

```bash
pip install pytest
pytest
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
