from pydantic import BaseModel, ConfigDict, Field


class SentimenItem(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    review_id: int
    # komentar ulasan di aplikasi maksimal 200 karakter (FS); batas di sini lebih longgar
    text: str = Field(min_length=1, max_length=500)


class SentimenRequest(BaseModel):
    items: list[SentimenItem] = Field(min_length=1, max_length=200)


class SentimenItemResult(BaseModel):
    review_id: int
    label: str  # "positif" atau "negatif"
    score: float  # 0..1, makin tinggi makin positif


class SentimenResponse(BaseModel):
    model_version: str
    items: list[SentimenItemResult]
