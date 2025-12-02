# AI-Driven News Research & Idea Generator  
_Backend Developer Intern Assessment Project_

This project implements an **AI-powered content intelligence engine** that converts a user’s topic into:
1. SEO-expanded keywords  
2. Web-scraped contextual information  
3. Fresh, LLM-generated news article ideas  

It evaluates backend engineering, async workflows, API design, data processing, and LLM integration.

---

##  Features

###  Backend (FastAPI)
- Async FastAPI service  
- `/process` endpoint handles entire workflow  
- Automatic LLM model selection & retry logic  
- Wikipedia scraping using `httpx` + `BeautifulSoup`  
- Error handling + fallbacks  
- JSON-validated responses using Pydantic  

###  LLM Integration (Gemini API)
- Generates:
  - SEO keyword expansions  
  - Final article ideas  
- Automatically selects a working Gemini model  
- Handles 404/unsupported model errors  
- Robust JSON parsing for LLM output  

###  Database (Supabase PostgreSQL)
- Stores:
  - user requests  
  - scraped data  
  - generated ideas  
- Uses Supabase Python client  
- Includes SQL schema for reproducibility  

###  Frontend (Minimal UI)
`index.html` provides:
- Clean input field  
- Live “steps” progress indicator  
- Card-based display of generated ideas  
- Works locally with no build system  

---

# Project Structure

seo_project/
│
├── main.py # Backend FastAPI app
├── index.html # Frontend UI
├── requirements.txt # Python deps
├── schema.sql # Database schema
├── list_generative_models.py # Tool to inspect Gemini models
├── .env.example # Template env file
├── Dockerfile # Optional deployment
├── .dockerignore
└── README.md