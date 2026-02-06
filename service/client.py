from dotenv import load_dotenv
import os
from .base_client import BaseVisionClient

load_dotenv()


class OpenAIClient(BaseVisionClient):
    """
    Клиент для OpenAI Vision моделей.
    """

    def __init__(self, model: str = 'gpt-4o-mini'):
        api_key = os.getenv("API_KEY_OPEN_AI")
        if not api_key:
            raise ValueError("API_KEY_OPEN_AI не найден в .env")

        super().__init__(
            api_key=api_key,
            model=model
        )


class XiaClient(BaseVisionClient):
    """
    Клиент для xAI (Grok Vision) через OpenAI-совместимый API.
    """

    def __init__(self, model: str = "grok-2-vision-latest"):
        api_key = os.getenv("API_KEY_XAI")
        if not api_key:
            raise ValueError("API_KEY_XAI не найден в .env")

        super().__init__(
            api_key=api_key,
            model=model,
            base_url="https://api.x.ai/v1"
        )
