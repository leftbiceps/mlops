# ДЗ2 · ResNet-18 в Kubernetes

[Манифесты](k8s/) · [Параметры проверки курса](check.yaml) · [Запрос](examples/request.json) · [Фото с калибровкой](examples/camera.json) · [Проверки CI](https://github.com/leftbiceps/mlops/actions/workflows/kubernetes-check.yml)

Сервис реализует HTTP API KServe V2 на порту 8080. Для запуска нужны `kubectl`, права администратора на учебном кластере, StorageClass по умолчанию с динамическим выделением томов и Metrics Server. Команды ниже выполняются из каталога `DZ2/`.

## Проверка скриптом курса

Все примеры используют локальный режим `-no-upload`. Он не расходует попытку и не отправляет отчёт. Задайте путь к выданному курсовому файлу для вашей ОС и архитектуры. В примере используется macOS на Apple Silicon.

```sh
HW2="$HOME/Downloads/hw2-darwin-arm64"
chmod u+x "$HW2"
kubectl config current-context
kubectl auth can-i '*' '*' --all-namespaces
kubectl get storageclass
kubectl top nodes
```

**Проверка уже развёрнутого сервиса.** Для первого запуска выберите свободный namespace. Скрипт развёртывания создаёт его, генерирует пароль Redis один раз и ждёт готовности модели. Повторный запуск сохраняет пароль и файлы модели.

```sh
./deploy.sh mlops-hw2
kubectl config set-context --current --namespace=mlops-hw2
"$HW2" -no-upload
```

Проверяющая программа находит Deployment в активном namespace. В [inference-config](k8s/00-config.yaml) заданы `request.json`, `UPDATE_IMAGE` и `db.json` для проверки рабочей копии. Если сервис развёрнут в нескольких namespace, выберите нужный в текущем контексте.

**Проверка с нуля.** Из каталога с `check.yaml` выполните команду ниже. Программа создаст временный namespace и пароль для ключа `password`, применит манифесты и удалит свои ресурсы. Предварительное развёртывание не требуется.

```sh
"$HW2" -manifests -no-upload
```

Запуск без `-no-upload` предназначен для сдачи и передаёт отчёт на сервер курса. Дождитесь подтверждения отправки перед выключением компьютера. Файлы проверяющей программы в репозиторий не входят.

## Проверка API

В первом терминале откройте доступ к сервису. Его DNS-адрес из другого Pod в том же namespace — `http://inference:8080`.

```sh
kubectl -n mlops-hw2 port-forward service/inference 8080:8080
```

Во втором терминале можно запросить метаданные и отправить RGB-кадр. В браузере на [localhost:8080](http://localhost:8080/) доступен интерфейс для фотографий.

```sh
curl -fsS http://127.0.0.1:8080/v2/models/resnet18
curl -fsS -H 'Content-Type: application/json' --data-binary @examples/request.json \
  http://127.0.0.1:8080/v2/models/resnet18/infer
```

Модель принимает `image` формата UINT8 с формой `[1,H,W,3]`. В метаданных переменные измерения обозначены `-1`. Сервис приводит кадр к 224×224. Ответ содержит 1 000 вероятностей `probabilities` и номер наиболее вероятного класса `class_id`. Порядок классов соответствует [меткам ImageNet](../DZ1/static/imagenet.txt).

## Как проверяются требования

| Компонент | Реализация |
|---|---|
| Deployment и Service | За ClusterIP работают две реплики `inference`. Запрос ресурсов на каждую — 400m CPU и 384 MiB памяти, лимиты — 1 CPU и 1 GiB. Образы для amd64 и arm64 закреплены по digest. |
| ConfigMap | Контейнер получает `MODEL_NAME` и `MODEL_PATH` из `inference-config`. После смены имени и перезапуска обновляются метаданные и пути запросов. |
| Job и PVC | `model-download` получает ONNX-файл с Hugging Face, проверяет SHA-256 и атомарно сохраняет его в `/models/resnet18.onnx`. При недоступности сети Job берёт те же веса из своего образа. Контейнеры сервера монтируют `inference-data` только для чтения. |
| Пробы | Init-контейнер ждёт файл. Uvicorn начинает обслуживать запросы после проверки весов и прогрева ResNet. Startup и readiness обращаются к `/v2/health/ready`, liveness — к `/v2/health/live`. |
| Обновление и откат | Вторая версия указана в `check.yaml` и ConfigMap. При обновлении и откате поле `versions` в метаданных модели проходит путь `["1"] → ["2"] → ["1"]`. |
| HPA | Цель — 65% от запрошенного CPU. Под нагрузкой число реплик растёт до трёх. После снятия нагрузки HPA возвращает две реплики с окном стабилизации 30 с. |
| База признаков | Redis и приложение читают пароль из `inference-db`. В Git хранится только описание Secret. Для ручного запуска используйте `deploy.sh`, чтобы заполнить его перед стартом контейнеров. Тестовые значения Redis живут в пределах запуска Pod базы. |

Том использует `ReadWriteOnce`. Для хранилища, допускающего подключение к одному узлу, обе реплики должны размещаться на этом узле. Локальная проверка использует односерверный k3d с `local-path`.

## Влияние признаков на результат

Ключ `camera:phone` задаёт усиление красного, зелёного и синего каналов. Сервис читает его для запросов с `parameters.camera_id=phone` и применяет коэффициенты до нормализации. Один и тот же снимок кошки даёт классы 285, 282, затем снова 285. Для вывода номера класса в примере нужен `jq`.

```sh
classify_photo() {
  curl -fsS -H 'Content-Type: application/json' --data-binary @examples/camera.json \
    http://127.0.0.1:8080/v2/models/resnet18/infer |
    jq '.outputs[] | select(.name == "class_id") | .data[0]'
}
classify_photo
kubectl -n mlops-hw2 exec deployment/feature-store -- redis-cli SET camera:phone '[1.5,1,0.3]'
classify_photo
kubectl -n mlops-hw2 exec deployment/feature-store -- redis-cli SET camera:phone '[1,1,1]'
classify_photo
```

Встроенный в ConfigMap запрос использует однотонный RGB-кадр, чтобы не хранить большой массив пикселей в конфигурации. Для него те же коэффициенты меняют класс с 623 на 111. Оба примера проходят через ResNet-18. Ответ вычисляется как индекс максимальной вероятности.

## Воспроизводимая проверка в CI

[Сборка образов](../.github/workflows/kubernetes-images.yml) публикует версии v1, v2 и Job в [GHCR](https://github.com/leftbiceps/mlops/pkgs/container/mlops). [Интеграционный тест](tests/verify.py) использует отдельный временный namespace, проверяет доступ по DNS, обе реплики, неизменность файлов на PVC после удаления Pod, смену имени, обновление, откат, Redis и масштабирование. Он также запускается в [GitHub Actions](../.github/workflows/kubernetes-check.yml).

```sh
python3 -m venv .venv
.venv/bin/python -m pip install PyYAML==6.0.3
.venv/bin/python -u tests/verify.py
```
