# MLOps · ResNet-18

| Работа | Что проверять |
|---|---|
| [ДЗ1](DZ1/) | HTTP KServe V2, веб-камера, Docker, [CI/CD](.github/workflows/image.yml) и [нагрузочный тест](DZ1/LOAD_TEST.md) |
| [ДЗ2](DZ2/) | Kubernetes, загрузка весов на PVC, пробы, обновление и откат, HPA и признаки PostgreSQL |

Для проверки второй работы перейдите в каталог `DZ2/`. В нём находятся `check.yaml`, `k8s/`, запросы и инструкция. Общий код HTTP API и инференса хранится в [DZ1/app.py](DZ1/app.py).
