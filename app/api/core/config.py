from pydantic_settings import BaseSettings, SettingsConfigDict

class Config(BaseSettings):

    API_URL: str = "http://api:8000"

    GROQ_API_KEY: str
    GOOGLE_API_KEY: str
    HF_TOKEN: str
    OMNI_API_KEY: str

    model_config = SettingsConfigDict(env_file=".env")

config = Config()