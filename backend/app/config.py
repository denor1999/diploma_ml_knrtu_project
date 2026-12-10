from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = "http://127.0.0.1:11434"
    default_model: str = "llama3.2:1b"
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    ml_model_path: Path = Path("models/pipeline.joblib")
    dataset_path: Path = Path("data/feature_rows.csv")

    @property
    def resolved_ml_model_path(self) -> Path:
        return self._resolve(self.ml_model_path)

    @property
    def resolved_dataset_path(self) -> Path:
        return self._resolve(self.dataset_path)

    @staticmethod
    def _resolve(path: Path) -> Path:
        if not path.is_absolute():
            return (BACKEND_DIR / path).resolve()
        return path


settings = Settings()
