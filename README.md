# AI Interview Preparation Platform

A web application for practicing technical, HR, behavioral, and programming interviews. Users can take mock interviews, receive feedback on their answers, and track their performance over time.

This project was developed as part of the MCA Mini Project at Banaras Hindu University (BHU).

**Live Website:** [AI Interview Preparation Platform](https://ai-interview-prep-ami-f55a.vercel.app/)

## Features

- User registration and login with secure password hashing and password strength validation.
- Custom mock interviews based on category, job role, difficulty level, and number of questions.
- Step-by-step interview flow with a progress indicator and the option to resume unfinished sessions.
- Answer evaluation using keyword matching, TF-IDF cosine similarity, and answer length.
- Gemini-powered feedback, suggested answers, and relevant follow-up questions when an API key is configured.
- Final performance report with strengths, areas for improvement, and a personalized 7-day study plan (with Gemini enabled).
- Dashboard with average score, best score, and recent interview sessions.
- Interview history and interactive performance charts using Chart.js.
- Automatic cleanup of abandoned interview sessions older than 24 hours.
- SQLite support for local development and PostgreSQL support for production.

## How It Works

1. Create an account or log in.
2. Select an interview category, job role, difficulty level, and question count.
3. Answer the questions one at a time.
4. Review the score, feedback, and matched or missing keywords after each answer.
5. View the final result and track your progress from the dashboard.

## Answer Evaluation

The application uses a lightweight NLP-based scoring system to evaluate answers against reference answers.

| Technique | Weight | Description |
| --- | ---: | --- |
| Keyword coverage | 50% | Checks how many expected keywords appear in the answer. |
| TF-IDF cosine similarity | 30% | Measures lexical similarity between the submitted and reference answers. |
| Answer length | 20% | Rewards sufficiently developed answers, with the length reward capped at 40 words. |

The NLP score is calculated on a scale of 0 to 10.

When Gemini is enabled, the application combines the NLP score with an LLM-based score:

```text
Final Score = (0.4 × NLP Score) + (0.6 × LLM Score)
```

Gemini also provides feedback, improved answers, follow-up questions, and a personalized study plan. If no API key is configured, the application falls back to NLP-only evaluation.

## Tech Stack

| Component | Technology |
| --- | --- |
| Frontend | HTML, CSS, JavaScript |
| Backend | Python 3.11+, Flask 3 |
| Database | SQLite (local), Neon PostgreSQL (production) |
| NLP | scikit-learn, TF-IDF, cosine similarity |
| Generative AI | Google Gemini API |
| Data visualization | Chart.js |
| Authentication and security | Werkzeug, Flask-WTF |
| Deployment | Vercel; Gunicorn and Render configuration also supported |

## Project Structure

```text
ai-interview-prep/
├── app.py                 # Flask routes, authentication and evaluation
├── questions.py           # Question bank and reference answers
├── requirements.txt       # Python dependencies
├── wsgi.py                # WSGI entry point
├── render.yaml            # Render deployment configuration
├── .env.example           # Environment variable template
├── templates/
│   ├── base.html
│   ├── auth.html
│   ├── dashboard.html
│   ├── interview.html
│   ├── feedback.html
│   ├── result.html
│   └── progress.html
├── static/
│   └── style.css
├── public/
│   └── static/            # Static assets for Vercel
└── interview.db           # Local SQLite database (generated at runtime)
```

## Getting Started

### Prerequisites

- Python 3.11 or later
- Git
- A Gemini API key (optional)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-interview-prep.git
cd ai-interview-prep
```

Replace `YOUR_USERNAME` with the repository owner's GitHub username.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```cmd
venv\Scripts\activate
```

On macOS or Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env`.

```cmd
copy .env.example .env
```

On macOS or Linux, use `cp .env.example .env` instead.

Generate a secure Flask secret key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Set the generated value as `SECRET_KEY` in `.env`. Add a Gemini API key if you want to enable the AI features.

| Variable | Purpose | Required |
| --- | --- | --- |
| `SECRET_KEY` | Signs Flask sessions and protects CSRF tokens | Yes |
| `DATABASE_URL` | PostgreSQL connection string | For PostgreSQL deployments |
| `GEMINI_API_KEY` | Enables Gemini-powered evaluation and feedback | No |
| `FLASK_DEBUG` | Enables Flask debug mode for development | No (default: `false`) |
| `PORT` | Port used by the hosting environment, if applicable | No |

Do not commit `.env`, database credentials, or API keys to GitHub.

### 5. Run the application

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

If `DATABASE_URL` is not set, the application uses SQLite. The local database and its tables are created on the first run, and the question bank is seeded from `questions.py`.

## Deployment

### Vercel and Neon PostgreSQL

The hosted version uses Vercel with a Neon PostgreSQL database.

1. Push the project to GitHub and import the repository at [Vercel](https://vercel.com/new).
2. Connect a Neon PostgreSQL database from the Storage section of the Vercel dashboard.
3. Confirm that `DATABASE_URL` is available in the project's environment variables.
4. Add `SECRET_KEY` and, optionally, `GEMINI_API_KEY` to the project environment variables.
5. Deploy or redeploy the application to apply the configuration.

Static assets for Vercel are located in `public/static/`. Use a persistent database rather than local SQLite for production deployments.

### Alternative: Render

The repository also includes a `render.yaml` configuration for deploying on [Render](https://render.com/).

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn wsgi:app`
- Runtime: Python 3.11
- Configure the required environment variables before starting the service.

For persistent storage, use PostgreSQL or configure a persistent disk if using SQLite and your hosting plan supports it. The documented optional disk mount path is `/opt/render/project/src/data`; ensure the SQLite database is configured to use that path before relying on it for persistence.

## Adding Interview Questions

The question bank is maintained in `questions.py`. New questions can be added to the `QUESTIONS` list using this format:

```python
(
    "Category",
    "Role",
    "Level",
    "Question text",
    "Reference answer",
    "keyword1,keyword2,keyword3"
)
```

For a fresh local development database, the SQLite file can be recreated to reseed the question bank. Back up the database first: deleting `interview.db` removes existing accounts and interview history. Do not delete the production database to update questions.

## Security

- Passwords are hashed using Werkzeug's scrypt hashing.
- Registration enforces a minimum of eight characters, including uppercase and lowercase letters, a digit, and a special character.
- Forms are protected with Flask-WTF CSRF tokens.
- Sensitive configuration is kept in environment variables.
- User answers are escaped in templates, and SQLite queries use parameterized statements.
- Debug mode is intended for local development, not production.

## About the Project

**Project:** AI Interview Preparation Platform  
**Course:** Master of Computer Applications (MCA)  
**Institution:** Banaras Hindu University (BHU)  
**Project Type:** MCA Mini Project

Developed for academic and educational use.
