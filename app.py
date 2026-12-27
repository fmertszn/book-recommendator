from fastapi import FastAPI, Query, Request
from fastapi.templating import Jinja2Templates
from recommend import recommend, search_titles


app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/recommend")
def get_recommendations(
    query: list[str] = Query(min_length=1, max_length=5),
    n: int = Query(10, ge=1, le=20),
    explore: float = Query(0.2, ge=0, le=0.5),
):
    return recommend(query, n, explore)

@app.get("/search")
def search(q: str = Query(min_length=2)):
    matches = search_titles(q.strip()).head(50)
    
    return [
        {"title": title, "image": image}
        for title, image in zip(matches["title"], matches["image_url"])
    ]