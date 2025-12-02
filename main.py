# main.py
import asyncio
import os
import json
import re
import time
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import create_client, Client
import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# Google Generative AI
import google.generativeai as genai

# -------------------------
# Load environment
# -------------------------
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# Optional: allow the user to bias towards a family (e.g. "flash" or "pro")
GEMINI_FAMILY_PREFERENCE = os.getenv("GEMINI_FAMILY_PREFERENCE", "flash").strip().lower()

print("SUPABASE_URL LOADED:", repr(SUPABASE_URL))
print("SUPABASE_KEY SET?:", bool(SUPABASE_KEY))
print("GEMINI_API_KEY SET?:", bool(GEMINI_API_KEY))
print("GEMINI_FAMILY_PREFERENCE:", GEMINI_FAMILY_PREFERENCE)

if not SUPABASE_URL or not SUPABASE_URL.startswith("https://") or ".supabase.co" not in SUPABASE_URL:
    raise RuntimeError(f"Invalid SUPABASE_URL: {SUPABASE_URL!r}. Set .env SUPABASE_URL=https://<project>.supabase.co")

if not SUPABASE_KEY:
    raise RuntimeError("Missing SUPABASE_KEY in .env")

if not GEMINI_API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY in .env")

# -------------------------
# Initialize Supabase
# -------------------------
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# -------------------------
# Configure genai (no model yet)
# -------------------------
genai.configure(api_key=GEMINI_API_KEY)

# Global model wrapper and name
_model_wrapper = None
MODEL_NAME = None

def pick_gemini_model(prefer_family: Optional[str] = None) -> str:
    """
    List available models and pick a model that supports content generation.
    Preference order:
      1) models whose name contains prefer_family (e.g., 'flash' or 'pro')
      2) models containing 'flash'
      3) models containing 'pro'
      4) first model that advertises generateContent / bidiGenerateContent / generate
    Returns the model name string (may include 'models/...').
    Raises RuntimeError if no suitable model found.
    """
    global MODEL_NAME
    preferred_methods = {"generateContent", "bidiGenerateContent", "generate"}
    try:
        models = genai.list_models()
    except Exception as e:
        raise RuntimeError(f"Failed to list Gemini models: {e}")

    # normalize model entries into tuples (name, supported_methods)
    normalized = []
    for m in models:
        try:
            name = m.get("name") if isinstance(m, dict) else getattr(m, "name", None)
            supported = m.get("supported_generation_methods") if isinstance(m, dict) else getattr(m, "supported_generation_methods", None)
            # make a set-like of supported methods
            if supported is None:
                supported_set = set()
            else:
                supported_set = set(supported) if isinstance(supported, (list, tuple, set)) else set([supported])
            normalized.append((name, supported_set))
        except Exception:
            continue

    # filter for those that support generation
    gen_candidates = [n for (n, s) in normalized if n and (preferred_methods & s)]
    if not gen_candidates:
        # no generation-capable models found
        raise RuntimeError("No Gemini models that support generation were found for this API key.")

    # ranking function: prefer family substring, then 'flash', then 'pro', then anything
    def rank(name: str) -> int:
        key = name.lower()
        score = 100
        if prefer_family and prefer_family in key:
            score -= 50
        if "flash" in key:
            score -= 20
        if "pro" in key:
            score -= 10
        # prefer shorter names a bit
        score += len(key) * 0
        return score

    gen_candidates.sort(key=rank)
    chosen = gen_candidates[0]
    MODEL_NAME = chosen
    print(f"pick_gemini_model -> selected: {chosen}")
    return chosen

def init_model_wrapper(model_name: Optional[str] = None):
    """
    Initialize the _model_wrapper for a given model_name.
    If model_name is None, run pick_gemini_model to select one.
    """
    global _model_wrapper, MODEL_NAME
    mn = model_name or MODEL_NAME
    if not mn:
        mn = pick_gemini_model(prefer_family=GEMINI_FAMILY_PREFERENCE)
    try:
        _model_wrapper = genai.GenerativeModel(mn)
        MODEL_NAME = mn
        print("Initialized GenerativeModel for:", mn)
    except Exception as e:
        # propagate the error with context
        raise RuntimeError(f"Failed to init GenerativeModel({mn}): {e}")

# Try to initialize at startup (best-effort)
try:
    init_model_wrapper()
except Exception as e:
    print("Warning: couldn't initialize model at startup:", e)
    # we'll attempt again on first call

# -------------------------
# FastAPI app + CORS
# -------------------------
app = FastAPI(title="SEO Content Generator API (Gemini)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Pydantic models
# -------------------------
class TopicRequest(BaseModel):
    topic: str

class ArticleIdea(BaseModel):
    headline: str
    summary: str
    target_audience: str

class ProcessResponse(BaseModel):
    request_id: str
    status: str
    message: str
    data: Optional[List[ArticleIdea]] = None

# -------------------------
# Gemini call wrapper with retry-on-404
# -------------------------
def _gemini_generate(prompt: str, model_name: Optional[str] = None, retry_on_404: bool = True) -> str:
    """
    Synchronous Gemini call wrapper.
    If a 404/unsupported-model error is observed, try re-selecting a model and retry once.
    Raises RuntimeError on failure.
    """
    global _model_wrapper, MODEL_NAME
    mn = model_name or MODEL_NAME
    if _model_wrapper is None:
        try:
            init_model_wrapper(mn)
        except Exception as e:
            raise RuntimeError(f"Unable to initialize Gemini model: {e}")

    try:
        resp = _model_wrapper.generate_content(prompt)
        text = getattr(resp, "text", None) or getattr(resp, "output", None) or str(resp)
        return text
    except Exception as e:
        err_str = str(e)
        print("\n🔥 GEMINI ERROR:", err_str)
        # detect 404 / unsupported-model messages
        if retry_on_404 and ("not found" in err_str.lower() or "not supported" in err_str.lower() or "404" in err_str.lower()):
            print("Model appears unsupported for this API/version. Attempting to pick an alternative model and retry once...")
            # attempt to pick a different model (exclude current)
            try:
                # list and pick next candidate
                models = genai.list_models()
                preferred_methods = {"generateContent", "bidiGenerateContent", "generate"}
                candidates = []
                for m in models:
                    try:
                        name = m.get("name") if isinstance(m, dict) else getattr(m, "name", None)
                        supported = m.get("supported_generation_methods") if isinstance(m, dict) else getattr(m, "supported_generation_methods", None)
                        supported_set = set(supported) if isinstance(supported, (list, tuple)) else set()
                        if name and (preferred_methods & supported_set) and name != MODEL_NAME:
                            candidates.append(name)
                    except Exception:
                        continue
                # sort with same heuristic
                candidates.sort(key=lambda nm: (0 if GEMINI_FAMILY_PREFERENCE in nm.lower() else 1, 0 if "flash" in nm.lower() else 1, nm))
                if candidates:
                    new_model = candidates[0]
                    print("Retrying with alternative model:", new_model)
                    try:
                        init_model_wrapper(new_model)
                        return _gemini_generate(prompt, model_name=new_model, retry_on_404=False)
                    except Exception as e2:
                        print("Retry init failed:", e2)
                else:
                    print("No alternative models found to retry.")
            except Exception as list_err:
                print("Failed to list models during retry:", list_err)
        raise RuntimeError(f"Gemini call failed: {e}")

# -------------------------
# Helper: robust parsing utilities
# -------------------------
def _extract_first_json_array(text: str) -> Optional[List]:
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
    except Exception:
        pass
    m = re.search(r"\[.*?\]", text, flags=re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return arr
        except Exception:
            pass
    return None

def _extract_json_object(text: str) -> Optional[dict]:
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"```[a-zA-Z]*", "", t)
        t = t.replace("```", "").strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None

# -------------------------
# 1. Generate SEO Keywords (Gemini) - robust
# -------------------------
async def generate_seo_keywords(topic: str) -> List[str]:
    prompt = (
        "You are an SEO expert. Generate EXACTLY 10 high-traffic, specific SEO search keywords "
        f"related to the topic: '{topic}'.\n\n"
        "Return ONLY a JSON array of strings. Example:\n"
        '["keyword 1", "keyword 2", ...]\n'
        "Do not include any additional text."
    )

    def normalize_list(lst: List[str]) -> List[str]:
        out = []
        seen = set()
        for item in lst:
            s = str(item).strip()
            if not s:
                continue
            key = s.lower()
            if key not in seen:
                seen.add(key)
                out.append(s)
            if len(out) >= 10:
                break
        i = 1
        while len(out) < 10:
            cand = f"{topic} {i}"
            if cand not in out:
                out.append(cand)
            i += 1
        return out[:10]

    for attempt in range(2):
        try:
            raw = await asyncio.to_thread(_gemini_generate, prompt)
        except Exception as e:
            print(f"Gemini keyword attempt {attempt+1} failed:", e)
            raw = ""

        arr = _extract_first_json_array(raw)
        if arr and isinstance(arr, list):
            try:
                return normalize_list([str(x) for x in arr])
            except Exception:
                pass

        # fallback: split lines/commas
        lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
        if lines:
            candidates = []
            for ln in lines:
                ln = re.sub(r"^[\-\*\d\.\)\s]+", "", ln)
                if "," in ln and len(lines) == 1:
                    parts = [p.strip() for p in ln.split(",") if p.strip()]
                    candidates.extend(parts)
                else:
                    candidates.append(ln)
            if candidates:
                return normalize_list(candidates)

    print("Keyword generator fallback used for topic:", topic)
    fallback = [f"{topic} trends", f"{topic} news", f"latest in {topic}"]
    i = 1
    while len(fallback) < 10:
        fallback.append(f"{topic} keyword {i}")
        i += 1
    return fallback[:10]

# -------------------------
# Scraper
# -------------------------
async def scrape_url(client: httpx.AsyncClient, keyword: str) -> dict:
    target_url = f"https://en.wikipedia.org/wiki/{keyword.replace(' ', '_')}"
    try:
        response = await client.get(target_url, follow_redirects=True, timeout=10.0)
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = [p.get_text() for p in soup.find_all("p")]
        text_content = " ".join(paragraphs[:3])
        return {
            "keyword": keyword,
            "url": target_url,
            "content": text_content[:1000],
        }
    except Exception:
        return {"keyword": keyword, "url": "failed", "content": ""}

# -------------------------
# 4. Generate Article Ideas (Gemini) - robust JSON-only prompt + parser
# -------------------------
async def generate_news_ideas(topic: str, context_data: List[dict]) -> List[ArticleIdea]:
    context_str = "\n".join([
        f"- Keyword: {d['keyword']}, Info: {d['content'][:200]}..."
        for d in context_data if d.get('content')
    ])

    prompt = f"""
You are an expert journalist AI.

Generate EXACTLY 5 fresh, unique news article ideas about the topic: "{topic}".

Use the scraped data below:
{context_str}

REQUIREMENTS:
- Return ONLY valid JSON (no explanations, no markdown, no code fences).
- Structure MUST be:

{{
  "ideas": [
    {{
      "headline": "string",
      "summary": "string (1-2 sentences)",
      "target_audience": "string"
    }},
    ...
  ]
}}

Output only the JSON object.
"""

    def parse_ideas(text: str) -> List[dict]:
        obj = _extract_json_object(text)
        if not obj:
            return []
        ideas = obj.get("ideas") if isinstance(obj, dict) else None
        if not isinstance(ideas, list):
            return []
        out = []
        for idea in ideas:
            if not isinstance(idea, dict):
                continue
            headline = str(idea.get("headline", "")).strip()
            summary = str(idea.get("summary", "")).strip()
            target = str(idea.get("target_audience", "")).strip()
            if not headline:
                continue
            out.append({
                "headline": headline,
                "summary": summary or "No summary provided.",
                "target_audience": target or "General"
            })
        return out

    for attempt in range(2):
        try:
            raw = await asyncio.to_thread(_gemini_generate, prompt)
        except Exception as e:
            print(f"Gemini ideas attempt {attempt+1} failed:", e)
            raw = ""

        parsed = parse_ideas(raw)
        if parsed:
            return [ArticleIdea(**p) for p in parsed]

    print("Idea generator fallback used for topic:", topic)
    fallback = []
    for i in range(1, 6):
        fallback.append(ArticleIdea(
            headline=f"{topic} — idea {i}",
            summary=f"A short article about {topic} (fallback idea {i}).",
            target_audience="General"
        ))
    return fallback

# -------------------------
# API Endpoints
# -------------------------
@app.post("/process", response_model=ProcessResponse)
async def process_topic(request: TopicRequest):
    # 1. Expand Keywords
    keywords = await generate_seo_keywords(request.topic)

    # 2. Async Scraping
    async with httpx.AsyncClient() as client:
        tasks = [scrape_url(client, kw) for kw in keywords]
        scraped_results = await asyncio.gather(*tasks)

    # 3. Store in Supabase
    project_res = supabase.table("project_requests").insert({"topic": request.topic}).execute()
    try:
        project_id = project_res.data[0]["id"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create project entry: {e}")

    db_rows = [
        {
            "request_id": project_id,
            "keyword": res["keyword"],
            "url": res["url"],
            "content": res["content"],
        }
        for res in scraped_results if res.get("content")
    ]
    if db_rows:
        supabase.table("scraped_data").insert(db_rows).execute()

    # 4. Generate final ideas
    final_ideas = await generate_news_ideas(request.topic, scraped_results)

    # Persist generated ideas into project row
    try:
        ideas_json = [idea.model_dump() for idea in final_ideas]
        supabase.table("project_requests").update({"generated_ideas": ideas_json}).eq("id", project_id).execute()
    except Exception as e:
        print("Warning: failed to update project with ideas:", e)

    return ProcessResponse(
        request_id=str(project_id),
        status="completed",
        message="Successfully processed topic",
        data=final_ideas
    )

@app.get("/history")
async def get_history():
    """Fetch previous runs from Supabase"""
    response = supabase.table("project_requests").select("*").order("created_at", desc=True).limit(10).execute()
    return response.data

# -------------------------
# Run server when executed directly
# -------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
