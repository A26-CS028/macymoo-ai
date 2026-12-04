from fastapi import APIRouter, Depends, HTTPException

from ..log import get_logger
from ..security import verify_secret
from .model import ModelUnavailable, predict
from .schemas import SentimenItemResult, SentimenRequest, SentimenResponse

logger = get_logger("sentimen")

router = APIRouter(prefix="/sentiment", tags=["sentimen"], dependencies=[Depends(verify_secret)])


# fungsi biasa (bukan async): scikit-learn memakai CPU, FastAPI menjalankannya di thread
@router.post("/predict", response_model=SentimenResponse)
def predict_sentiment(req: SentimenRequest):
    try:
        model_version, hasil = predict([item.text for item in req.items])
    except ModelUnavailable as e:
        # Express tetap menampilkan ulasan tanpa label sentimen
        logger.error("Model sentimen tidak bisa dipakai: %s", e)
        raise HTTPException(503, "Sentiment unavailable")
    return SentimenResponse(
        model_version=model_version,
        items=[SentimenItemResult(review_id=item.review_id, label=label, score=score)
               for item, (label, score) in zip(req.items, hasil)],
    )
