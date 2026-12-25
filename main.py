

from contextlib import asynccontextmanager

from fastapi import FastAPI

from db.session import engine
from models import candidate_profile_model  # noqa: F401  (registers CandidateProfile table)
from models.job_model import Base
from routes.agent_routes import router as agent_router
from routes.job_route import router
from services.agent_graph import close_agent_checkpointer


@asynccontextmanager
async def lifespan(app: FastAPI):

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        print("Starting app")
    try:
        yield
    finally:
        await close_agent_checkpointer()

app=FastAPI(lifespan=lifespan)

app.include_router(router)
app.include_router(agent_router)


@app.get("/")
async def read_root():
    return {"Hello": "World"}


