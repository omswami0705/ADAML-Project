"""Load local application settings for the FastAPI entry point and trace workspace."""
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_prefix="ADAML_", extra="ignore"
    )
    port: int = Field(default=8765, ge=1, le=65535)
    workspace: Path = Path("workspace")

    @property
    def workspace_path(self) -> Path:
        return ROOT / self.workspace
