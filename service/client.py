import os
from typing import Dict

from dotenv import load_dotenv
from openai import OpenAI

from utils.functions import get_image, get_prompt

load_dotenv()


class XiaClient:
    def __init__(self, model: str = "grok-2-vision-latest"):
        self.api_key = os.getenv('API_KEY_XAI')
        if not self.api_key:
            raise ValueError("API_KEY_XAI не найден в .env файле")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url='https://api.x.ai/v1'
        )

        self.model = model

    def __getattr__(self, item):
        """Прокидываем все методы/атрибуты напрямую к OpenAI клиенту"""
        return getattr(self.client, item)


    def parse_image(self, file_name: str) -> str:
        """
        Парсит изображение: загружает файл → отправляет в Grok Vision → возвращает текст-ответ.

        :param file_name: имя файла (или относительный/абсолютный путь)
        :return: текст ответа от модели
        """
        # 1. Получаем обработанное изображение (base64 + mime)
        image_data: Dict[str, str] = get_image(file_name)
        base64_image = image_data["base64"]
        mime_type = image_data.get("mime_type", "image/jpeg")  # fallback на jpeg

        prompt_text = get_prompt()

        # 3. Формируем сообщение в формате OpenAI / xAI vision
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt_text
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}"
                        }
                    }
                ]
            }
        ]

        # 5. Отправляем запрос
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=250,
            temperature=0.3,
            top_p=0.95,
        )

        # 6. Извлекаем текст ответа
        if not response.choices:
            raise ValueError("Модель не вернула ответ (пустой choices)")

        answer = response.choices[0].message.content.strip()

        print(f'[DEB] - {answer}')

        # Опционально: можно вернуть больше данных
        # return {
        #     "text": answer,
        #     "model": model_name,
        #     "usage": response.usage
        # }

        return answer



class OpenAIClient():
    pass