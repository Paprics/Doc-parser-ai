from service.client import XiaClient, OpenAIClient


def parse(model: str = 'xia'):
    if model == 'xia':
        client = XiaClient()
    elif model == 'open_ai':
        client = OpenAIClient()
    else:
        raise ValueError("Только 'xia' или 'open_ai'")

    response = client.parse_image('IMG_20240913_113627.jpg')

    print(f'[AGENT]: {response}')


if __name__ == "__main__":
    model = 'xia'
    parse(model)