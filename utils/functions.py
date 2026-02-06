import os
import base64
from typing import Dict
from PIL import Image
from io import BytesIO

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_image(file_name: str, max_side_px: int = 1536, max_file_mb: float = 5.0) -> Dict[str, str]:
    """
    Читает изображение, уменьшает если нужно, возвращает base64 + mime_type.

    :param file_path: путь к файлу
    :param max_side_px: максимальный размер длинной стороны (для экономии токенов)
    :param max_file_mb: грубый лимит размера файла до открытия (быстрый отсев)
    :return: {"base64": str, "mime_type": str}
    """
    IMAGE_PATH = PROJECT_ROOT / 'input_data' / file_name
    file_path = f'input_data/{file_name}'

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    file_size_mb = os.path.getsize(file_path) / (1024 ** 2)
    if file_size_mb > max_file_mb:
        print(f"Предупреждение: файл {file_size_mb:.1f} MB — будет обработан, но может быть тяжёлым")

    # Определяем mime по расширению
    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        mime_type = "image/jpeg"
        save_format = "JPEG"
    elif ext == ".png":
        mime_type = "image/png"
        save_format = "PNG"
    else:
        raise ValueError(f"Поддерживаются только .jpg/.jpeg/.png, получено: {ext}")

    # Открываем изображение
    with Image.open(file_path) as img:
        width, height = img.size

        # Resize, если нужно (сохраняем пропорции)
        if max(width, height) > max_side_px:
            ratio = max_side_px / max(width, height)
            new_size = (int(width * ratio), int(height * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            print(f"Изображение уменьшено: {width}x{height} → {new_size[0]}x{new_size[1]}")

        # Сохраняем в буфер с оптимизацией
        buffer = BytesIO()
        if save_format == "JPEG":
            img.save(buffer, format="JPEG", quality=85, optimize=True)
        else:
            img.save(buffer, format="PNG", optimize=True)

        image_bytes = buffer.getvalue()

    # Кодируем в base64
    base64_str = base64.b64encode(image_bytes).decode("utf-8")

    return {
        "base64": base64_str,
        "mime_type": mime_type
    }


def get_prompt():
    PROMPT_PATH = PROJECT_ROOT / 'input_data' / 'prompt.txt'
    if not PROMPT_PATH.is_file():
        raise FileNotFoundError(f"Промпт не найден по пути: {PROMPT_PATH}")

    with open(PROMPT_PATH, encoding="utf-8") as f:
        return f.read().strip()


def write_data():
    pass

