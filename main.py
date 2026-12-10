import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env") 


def env_list(nama: str, default: str = "") -> list[str]:
    return [x.strip() for x in os.getenv(nama, default).split(",") if x.strip()]


_model_path = Path(os.getenv("MODEL_PATH", "model_stres_rf.pkl"))
MODEL_PATH = _model_path if _model_path.is_absolute() else BASE_DIR / _model_path
CORS_ORIGINS = env_list("CORS_ORIGINS")
ENABLE_DOCS = os.getenv("ENABLE_DOCS").lower() == "true"

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model di-load sekali saat server start
    if not MODEL_PATH.exists():
        raise RuntimeError(f"File model tidak ditemukan: {MODEL_PATH}")
    paket = joblib.load(MODEL_PATH)
    ml["model"] = paket["model"]
    ml["peta"] = paket["peta"]
    ml["label"] = paket["label"]
    ml["fitur"] = list(paket["peta"].keys())
    yield
    ml.clear()


app = FastAPI(
    title="API Prediksi Stres Akademik Mahasiswa",
    description="Prediksi tingkat stres (Rendah/Sedang/Tinggi) dengan Random Forest.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class InputMahasiswa(BaseModel):
    durasi_tidur: Literal["Kurang", "Cukup", "Optimal"] = Field(
        ..., description="Kurang (<6 jam), Cukup (6-7 jam), Optimal (>7 jam)")
    beban_tugas: Literal["Ringan", "Sedang", "Berat"] = Field(
        ..., description="Ringan (1-2/minggu), Sedang (3-5/minggu), Berat (>5/minggu)")
    penggunaan_gawai: Literal["Sebentar", "Sedang", "Lama"] = Field(
        ..., description="Sebentar (<4 jam/hari), Sedang (4-8 jam/hari), Lama (>8 jam/hari)")
    kecemasan_akademik: Literal["Rendah", "Sedang", "Tinggi"]
    dukungan_sosial: Literal["Kurang", "Cukup", "Kuat"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "durasi_tidur": "Kurang",
                "beban_tugas": "Berat",
                "penggunaan_gawai": "Lama",
                "kecemasan_akademik": "Tinggi",
                "dukungan_sosial": "Kurang",
            }
        }
    }


class HasilPrediksi(BaseModel):
    tingkat_stres: Literal["Rendah", "Sedang", "Tinggi"]
    probabilitas: dict[str, float]

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": "model" in ml,
        "cors_origins": CORS_ORIGINS,
    }

@app.post("/predict", response_model=HasilPrediksi)
def predict(data: InputMahasiswa):
    try:
        nilai = data.model_dump()
        x = pd.DataFrame(
            [[ml["peta"][k][nilai[k]] for k in ml["fitur"]]],
            columns=ml["fitur"],
        )
        model = ml["model"]
        kelas = int(model.predict(x)[0])
        proba = model.predict_proba(x)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memprediksi: {e}")

    return HasilPrediksi(
        tingkat_stres=ml["label"][kelas],
        probabilitas={
            ml["label"][int(c)]: round(float(p), 4)
            for c, p in zip(model.classes_, proba)
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )