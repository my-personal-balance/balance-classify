from fastapi import FastAPI
import uvicorn

from src.api import router


def create_app():
    app = FastAPI(title="Balance Classify API", version="0.1.0")
    return app


app = create_app()
app.include_router(router)


def main():
    uvicorn.run(app, host="0.0.0.0", port=8000)
