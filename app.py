from fastapi import FastAPI, Query
from recommend import recommend


app = FastAPI()

@app.get("/recommend")
def get_recommendations(
    query: str = Query(min_length=1),
    n: int = Query(10, ge=1, le=20)
):
    return recommend(query, n)