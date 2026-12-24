# ResNet-18 с камерой телефона

Сервис распознаёт объекты на фотографиях по 1 000 классам ImageNet. Веб-страница показывает три наиболее вероятных класса. Она использует тот же HTTP API KServe V2, что и автоматическая проверка. Веса и метки входят в образ. [Модель на Hugging Face](https://huggingface.co/onnxmodelzoo/resnet18_Opset17_torch_hub) · [Происхождение весов](model/README.md)

## Запуск

```sh
docker pull ghcr.io/leftbiceps/mlops:latest
docker run --rm --cpus=4 --memory=2g -p 8080:8080 ghcr.io/leftbiceps/mlops:latest
```

На компьютере открой [localhost:8080](http://localhost:8080). На телефоне подключись к той же Wi-Fi-сети и открой `http://<IP компьютера>:8080/`. На Mac адрес Wi-Fi обычно показывает `ipconfig getifaddr en0`. Нажми **Снять фото** или **Из галереи**. Браузер подготовит квадрат из центра фотографии и отправит только RGB-пиксели. Ответ придёт автоматически. Кнопка **Распознать пример** позволяет проверить весь путь на фотографии кошки.

Для сборки из каталога `DZ1/` выполни `docker build -t resnet-hw1 .`, затем используй `resnet-hw1` в команде запуска. Сборка требует интернета. Запущенному контейнеру доступны все файлы модели локально.

## Контракт для проверки

Для таблицы курса укажите образ `ghcr.io/leftbiceps/mlops:latest`, тип `rest`, имя модели `resnet18` и порт `8080`. Контейнер самодостаточен. Для воспроизведения конкретного запуска CI можно заменить `latest` на полный SHA опубликованной сборки.

Модель `resnet18`, версия `1`, порт `8080`. Вход `image` типа `UINT8` с формой `[1,224,224,3]`, каналы RGB, пиксели 0–255. Выход `probabilities` типа `FP32` с формой `[1,1000]`. Индекс вероятности соответствует строке файла меток при отсчёте с нуля. [Метки](static/imagenet.txt) · [Спецификация KServe Open Inference Protocol](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md)

| Метод | Путь | Ответ |
|---|---|---|
| GET | `/v2` | Имя сервера и расширения |
| GET | `/v2/health/live`, `/v2/health/ready` | Состояние сервера |
| POST | `/v2/repository/index` | Имя и версия доступной модели, расширение `model_repository_index` |
| GET | `/v2/models/resnet18` | Сигнатуры входа и выхода |
| GET | `/v2/models/resnet18/ready` | Готовность модели |
| POST | `/v2/models/resnet18/infer` | Вероятности классов |

Три модельных маршрута также принимают `/versions/1` сразу после имени модели. Сервис принимает плоский массив в row-major и корректно вложенный массив. Возвращает переданный `id`, обрабатывает запрос конкретного выхода и отвечает JSON-объектом `{"error":"…"}` на ошибки. Лимит тела запроса — 4 МиБ.

Пример запроса с формой и типом из метаданных использует только Python 3.

```python
import json
import math
from urllib.request import Request, urlopen

url = "http://localhost:8080/v2/models/resnet18"
with urlopen(url) as response:
    tensor, = json.load(response)["inputs"]
tensor["data"] = [128] * math.prod(tensor["shape"])
body = json.dumps({"id": "demo", "inputs": [tensor]}).encode()
request = Request(url + "/infer", data=body, headers={"Content-Type": "application/json"})
with urlopen(request) as response:
    scores = json.load(response)["outputs"][0]["data"]
print("Индекс класса:", max(range(len(scores)), key=scores.__getitem__))
```

## Сборка и проверки

GitHub Actions собирает и тестирует образы на Linux/amd64 и Linux/arm64. Контрактные тесты строят запросы из метаданных, проверяют реальные предсказания на фото, обе формы тензора и ошибки валидации. После успешных проверок ветки `main` пайплайн публикует эти же образы в GHCR под тегами `latest` и полного SHA коммита. Артефакты `checks-*` содержат SPDX SBOM и результаты короткого нагрузочного теста. [Workflow](../.github/workflows/image.yml) · [Запуски CI](https://github.com/leftbiceps/mlops/actions/workflows/image.yml)

HTTP обслуживают FastAPI и Uvicorn. Один процесс загружает модель и допускает до четырёх одновременных вычислений с одним потоком BLAS на каждое. Граф исполняет `onnx.reference.ReferenceEvaluator`. Для `Conv` и `MaxPool` в [отдельном контейнере ДЗ1](standalone.py) используются векторные операции NumPy из зависимостей ONNX. Контейнер работает без root и поддерживает файловую систему только для чтения. [Зависимости](requirements.lock)

Перед публикацией [тест эквивалентности](tests/test_equivalence.py) сравнивает все 1 000 вероятностей с исходным ONNX на чёрном, белом и случайном кадрах, а также на фотографии. Дополнительно CI проверяет запуск и серию из 16 запросов с 8 клиентами и лимитом 2 секунды на запрос. Это собственный порог регрессии проекта.

```sh
python3 tests/test_contract.py
python3 scripts/load.py
python3 scripts/load.py --requests 16 --clients 8 --timeout 2
```

Результат локального замера и условия запуска приведены в [коротком нагрузочном отчёте](LOAD_TEST.md).
