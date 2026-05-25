from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mlx_model: str = "mlx-community/Llama-3.2-3B-Instruct-4bit"
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def model_id(self) -> str:
        return self.mlx_model.split("/")[-1]


settings = Settings()
