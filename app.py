from fastapi import FastAPI, Query, Request
from fastapi.templating import Jinja2Templates
from recommend import recommend


app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/recommend")
def get_recommendations(
    query: list[str] = Query(min_length=1, max_length=5),
    n: int = Query(10, ge=1, le=20)
):
    return recommend(query, n)