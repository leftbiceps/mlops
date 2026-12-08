# ResNet-18

Предобученная ResNet-18 из Torch Hub, экспорт ONNX Model Zoo для opset 17, классификация ImageNet-1K. Ревизия Hugging Face `e26d53a8739a8b3510a63423062a2eefd07673bd`, файл весит 46 748 516 байт. Docker загружает его при сборке и проверяет SHA-256 `eef70310eb26bdbc70babb290ee3239599ea9aed406bade711e3d2693b9d20e8`. При запуске веса уже в образе. [Модель и лицензия Apache-2.0](https://huggingface.co/onnxmodelzoo/resnet18_Opset17_torch_hub/tree/e26d53a8739a8b3510a63423062a2eefd07673bd)

Порядок меток соответствует ImageNet-1K. Для фотографии сохраняются пропорции, короткая сторона приводится к 256 пикселям, из центра берётся квадрат 224×224. Сервер нормализует каналы RGB и вычисляет softmax. [Предобработка torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [Метки классов](https://github.com/pytorch/hub/blob/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/imagenet_classes.txt)

Демонстрационная фотография Chelsea — Stéfan van der Walt, CC0. [Источник фотографии](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)
