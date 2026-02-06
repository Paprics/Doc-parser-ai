from typing import Dict

from dotenv import load_dotenv
from openai import OpenAI

from utils.functions import get_image, get_prompt

load_dotenv()


class BaseVisionClient:
    """
    Базовый клиент для Vision-моделей, совместимых с OpenAI API.

    Отвечает за:
    - инициализацию OpenAI-клиента
    - формирование vision-запроса
    - отправку изображения + текстового промпта
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
    ):
        """
        :param api_key: API-ключ провайдера (OpenAI / xAI и т.п.)
        :param model: имя модели
        :param base_url: кастомный base_url (если требуется)
        """
        if not api_key:
            raise ValueError("API key не задан")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model = model

    def __getattr__(self, item):
        """
        Проксирует доступ к методам и атрибутам OpenAI-клиента.
        Позволяет использовать BaseVisionClient как drop-in wrapper.
        """
        return getattr(self.client, item)

    def parse_image(self, file_name: str) -> str:
        """
        Отправляет изображение в vision-модель и возвращает текстовый ответ.

        :param file_name: путь к изображению
        :return: текст ответа модели
        """
        # Загружаем изображение и кодируем в base64
        image_data: Dict[str, str] = get_image(file_name)

        base64_image = image_data["base64"]
        mime_type = image_data.get("mime_type", "image/jpeg")

        # Получаем текстовый промпт
        prompt_text = get_prompt()

        # Формируем сообщение в формате vision API
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}"
                        }
                    }
                ]
            }
        ]

        # Отправляем запрос
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=250,
            temperature=0.3,
            top_p=0.95,
        )

        if not response.choices:
            raise ValueError("Модель не вернула ответ (choices пуст)")

        return response.choices[0].message.content.strip()