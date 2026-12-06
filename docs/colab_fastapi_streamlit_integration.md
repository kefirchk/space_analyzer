# Интеграция Colab CLIP с FastAPI и Streamlit

Порядок: экспорт Colab ZIP -> `scripts/import_colab_export.py` -> `scripts/build_embeddings.py` -> запуск API и Streamlit.

Веса и processor должны происходить из одного каталога `clip_model/`. Для модели и эмбеддингов используется один `model_name` (`openai/clip-vit-base-patch32`) и версия (`finetuned`). Это важно: поиск сравнивает векторы только одной версии модели.

`/api/search/image` выполняет image-to-image поиск по image embeddings. `/api/classify/image` использует текстовые описания классов и CLIP similarity; возвращаемые softmax scores относительные и не являются калиброванными вероятностями.

MongoDB хранит embeddings с ключом sample_id + model_name + model_version + modality. Пересчёт эмбеддингов обязателен после импорта весов.
