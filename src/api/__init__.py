from fastapi import APIRouter
from src.api.ping import router as ping_router
from src.api.classify import router as classify_router

router = APIRouter()

router.include_router(ping_router)
router.include_router(classify_router)
