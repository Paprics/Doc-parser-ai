from service.client import XiaClient, OpenAIClient
from settings import OPEN_AI_MODEL, XAI_MODEL


def parse(provider: str = 'xia'):
    if provider == 'xia':
        client = XiaClient(model=XAI_MODEL)
    elif provider == 'open_ai':
        client = OpenAIClient(model=OPEN_AI_MODEL)
    else:
        raise ValueError("provider должен быть 'xia' или 'open_ai'")

    response = client.parse_image('IMG_20240913_113627.jpg')

    print(f'[AGENT]: {response}')


if __name__ == "__main__":
    # provider = 'xia'
    provider = 'open_ai'
    parse(provider)