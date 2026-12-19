# ДЗ2 · ResNet-18 в Kubernetes

Сервис принимает запросы KServe V2 по HTTP на порту **8080**. Модель по умолчанию — `resnet18`. Манифесты применяются в выбранном namespace. Для запуска из корня репозитория доступны ссылки на те же файлы. [Параметры проверки](check.yaml) · [Манифесты](k8s/) · [Обычный запрос](examples/request.json) · [Запрос с признаками](examples/camera.json)

## Запуск и проверка

Выполняйте команды из `DZ2/`. Для проверки курса нужны административный контекст, StorageClass по умолчанию с динамическим выделением тома и Metrics Server для HPA. В примере используется отдельный namespace.

```sh
kubectl config current-context
kubectl auth can-i '*' '*' --all-namespaces
kubectl top nodes
kubectl get storageclass
kubectl create namespace mlops-dz2
kubectl -n mlops-dz2 apply -f k8s/
kubectl -n mlops-dz2 wait --for=condition=complete job/model-download --timeout=600s
kubectl -n mlops-dz2 rollout status deployment/inference --timeout=180s
kubectl -n mlops-dz2 rollout status deployment/feature-store --timeout=180s
kubectl -n mlops-dz2 get pods,svc,pvc,jobs,hpa
kubectl -n mlops-dz2 port-forward service/inference 8080:8080
```

Для уже развёрнутого namespace достаточно последней команды. В другом терминале из `DZ2/` проверьте метаданные и выполните inference. В браузере по адресу [localhost:8080](http://localhost:8080/) также доступен интерфейс для фотографий из ДЗ1.

```sh
curl -fsS http://127.0.0.1:8080/v2
curl -fsS http://127.0.0.1:8080/v2/models/resnet18
curl -fsS -H 'Content-Type: application/json' --data-binary @examples/request.json \
  http://127.0.0.1:8080/v2/models/resnet18/infer
```

Внутри namespace адрес сервиса — `http://inference:8080`. Пример содержит готовый RGB-тензор `UINT8 [1,224,224,3]`, ответ — 1 000 вероятностей `FP32 [1,1000]`. Выходы соответствуют [меткам ImageNet](../DZ1/static/imagenet.txt).

## Автоматический прогон

Скрипт использует текущий контекст, создаёт новый namespace со случайным именем и удаляет его в конце. Он проверяет обе реплики, port-forward, отдельный Pod с доступом по DNS, смену имени, восстановление Pod, обновление и откат, PostgreSQL и масштабирование. Весь прогон запускается в GitHub Actions на отдельном кластере. [Скрипт](tests/verify.py) · [Запуски проверки](https://github.com/leftbiceps/mlops/actions/workflows/kubernetes-check.yml)

```sh
python3 -m venv .venv
.venv/bin/python -m pip install PyYAML==6.0.3
.venv/bin/python -u tests/verify.py
```

## Что проверяет каждое задание

| Компонент | Реализация и наблюдаемый результат |
|---|---|
| Deployment и Service | `inference` запускает две реплики за ClusterIP. Каждая запрашивает 400m CPU и 384 MiB памяти, лимиты — 1 CPU и 1 GiB. В манифестах закреплены SHA-256 образов для amd64 и arm64. |
| ConfigMap | `MODEL_NAME` и `MODEL_PATH` передаются через `configMapKeyRef` из `inference-config`. После смены имени и `kubectl rollout restart` меняются имя в `/v2`, модельные маршруты и ответ inference. |
| Хранение | Job `model-download` скачивает закреплённую ревизию с Hugging Face, проверяет SHA-256 и атомарно помещает веса в `/models/resnet18.onnx`. При сетевой ошибке доступны те же проверенные веса в образе Job из ДЗ1. Повторный запуск Job переиспользует корректный файл. |
| Перезапуск | Только Job пишет в PVC `inference-data`. Init-контейнер ждёт готовый файл. Все реплики монтируют том только для чтения. Тест сравнивает хеш и время изменения файла до и после удаления Pod, а также время завершения Job. |
| Пробы | Uvicorn начинает принимать запросы после проверки файла и прогрева ResNet-18. Startup и readiness используют `/v2/health/ready`, liveness — `/v2/health/live`. |
| Обновление | `kubectl set image` меняет образ контейнера `inference`. Версия сервера в `GET /v2` проходит путь `1.0 → 2.0 → 1.0` после `rollout undo`. Версия модели в метаданных и в ответе inference меняется синхронно. |
| HPA | Целевая загрузка — 65% от запроса CPU. Четыре клиента из Pod `dns-load` вызывают реальный inference. HPA увеличивает число реплик с двух до трёх и возвращает к двум после снятия нагрузки. Окно стабилизации при уменьшении — 30 секунд. |
| PostgreSQL | Временные пароли генерируются при первом запуске Job. У его ServiceAccount есть только `get` и `patch` для Secret `inference-db`. Сервис получает пользователя с правом SELECT, база хранит тестовые данные в `emptyDir` и создаёт их заново при замене Pod базы. |

PVC использует `ReadWriteOnce`, что допускает несколько Pod на одном узле. Для томов с ограничением подключения к одному узлу реплики должны размещаться вместе. Локальная проверка использует k3s с `local-path`.

## Проверка признаков

Для камеры `phone` сервис читает из PostgreSQL коэффициенты красного, зелёного и синего каналов перед нормализацией. Один и тот же снимок кошки показывает влияние признаков на вход модели. Команды ниже выполняются при работающем port-forward. Для вывода только наиболее вероятного класса используется `jq`.

```sh
classify_photo() {
  curl -fsS -H 'Content-Type: application/json' --data-binary @examples/camera.json \
    http://127.0.0.1:8080/v2/models/resnet18/infer |
    jq '.outputs[0].data | to_entries | max_by(.value)'
}
classify_photo
kubectl -n mlops-dz2 exec deployment/feature-store -- psql -U postgres -d features \
  -c "UPDATE camera_features SET red=1.5, green=1, blue=0.3 WHERE camera_id='phone'"
classify_photo
kubectl -n mlops-dz2 exec deployment/feature-store -- psql -U postgres -d features \
  -c "UPDATE camera_features SET red=1, green=1, blue=1 WHERE camera_id='phone'"
classify_photo
```

Ожидаемый результат для примера — `285 (Egyptian cat) → 282 (tiger cat) → 285 (Egyptian cat)`. Обычный запрос без `parameters.camera_id` использует исходные RGB-значения.

## Сборка и обновление

В GitHub Actions обе версии собираются из общего [сервиса ДЗ1](../DZ1/app.py) и [модуля признаков](serve.py) с разными значениями `MODEL_VERSION`. Веса поставляет отдельный образ Job. Все три образа опубликованы в том же публичном пакете GHCR под отдельными тегами `dz2-<commit>-v1`, `dz2-<commit>-v2` и `dz2-<commit>-download`. [Сборка образов](../.github/workflows/kubernetes-images.yml) · [Пакет GHCR](https://github.com/leftbiceps/mlops/pkgs/container/mlops)

Для ручного обновления и отката используйте окружение с PyYAML из раздела автоматической проверки. После каждой смены Pod запускайте port-forward заново, чтобы проверить `GET /v2`.

```sh
image_v2=$(.venv/bin/python -c 'import yaml; print(yaml.safe_load(open("check.yaml"))["update"]["image"])')
kubectl -n mlops-dz2 set image deployment/inference "inference=$image_v2"
kubectl -n mlops-dz2 rollout status deployment/inference
kubectl -n mlops-dz2 exec deployment/inference -c inference -- python -c \
  'from urllib.request import urlopen; print(urlopen("http://127.0.0.1:8080/v2").read().decode())'
kubectl -n mlops-dz2 rollout undo deployment/inference
kubectl -n mlops-dz2 rollout status deployment/inference
kubectl -n mlops-dz2 exec deployment/inference -c inference -- python -c \
  'from urllib.request import urlopen; print(urlopen("http://127.0.0.1:8080/v2").read().decode())'
```
