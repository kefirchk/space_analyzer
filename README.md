# Space Analyzer

Интеллектуальная система сбора, хранения и мультимодального анализа астрономических изображений и текстовых описаний. Проект объединяет открытые астрономические источники, нормализует метаданные, контролирует качество изображений и предоставляет поиск на основе CLIP.

## Возможности

- сбор материалов из NASA Image and Video Library, NASA APOD, ESA/Hubble и RSS/Atom;
- единая схема метаданных, проверка изображений и поиск точных дубликатов;
- каталог материалов с фильтрами и постраничным просмотром;
- хранение метаданных и векторов в MongoDB, файлов изображений – в локальном хранилище;
- CLIP-эмбеддинги, поиск по тексту и изображению, поиск похожих материалов;
- Zero-shot классификация и аналитика коллекций;
- подготовка проверенного датасета и экспериментальное дообучение CLIP;
- веб-интерфейс и REST API.

## Архитектура и структура

```text
NASA / ESA-Hubble / RSS -> Collectors -> Normalization + Quality
                                            |
                                      Application services
                                        /           \
                                    MongoDB       File storage
                                        \           /
                                         FastAPI API
                                             |
                                        Web frontend
```

```text
backend/app/
  api/             FastAPI endpoints
  collectors/      NASA, ESA/Hubble, RSS/Atom
  core/            settings, logging, serialization
  database/        MongoDB repository, image storage
  ml/              CLIP, training, evaluation, metrics
  normalization/   record normalization and quality checks
  schemas/         data and API schemas
  services/        collection, catalog, search, analytics, jobs
frontend/
  web/             основной HTML/CSS/JavaScript интерфейс
  streamlit/       legacy Streamlit client
scripts/           запуск, сбор, импорт и подготовка данных
tests/             automated tests
docs/              architecture and workflow notes
data/              runtime data and curated datasets
models/            local model artifacts
```

## Требования

- Python 3.11 или 3.12 (рекомендуется Python 3.11);
- Docker Desktop / Docker Engine для MongoDB;
- интернет для сбора материалов и загрузки CLIP;
- для обучения предпочтительна NVIDIA GPU; CPU поддерживается для инференса.

## Установка

Из корневого каталога проекта.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Отредактируйте `.env`: укажите NASA API key при необходимости и проверьте параметры MongoDB и CLIP. Не публикуйте `.env` и не передавайте его в архивах.

## Запуск

```bash
docker compose up -d mongodb
python scripts/run.py all
```

| Компонент | Адрес |
|---|---|
| Web UI | http://127.0.0.1:5173 |
| REST API | http://127.0.0.1:8000 |
| Swagger UI | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/api/health |

Независимый запуск:

```bash
python scripts/run.py backend
python scripts/run.py frontend
```

Прямые команды:

```bash
uvicorn backend.app.api.main:app --host 127.0.0.1 --port 8000 --reload
python -m http.server 5173 --bind 127.0.0.1 --directory frontend/web
```

Устаревший Streamlit-клиент, если он нужен:

```bash
streamlit run frontend/streamlit/app.py
```

## Основные сценарии

Сбор и проверка:

```bash
python scripts/collect_multisource_samples.py
python scripts/check_space_samples.py
python scripts/collect_multisource_samples.py --library-count 10 --apod-count 8 --esa-count 8
```

MongoDB:

```bash
python scripts/init_mongodb.py
python scripts/sync_samples_to_mongodb.py
```

Подготовка датасета:

```bash
python scripts/build_clip_dataset.py
```

До обучения необходимо вручную проверить пары изображение–текст, лицензии и отсутствие пересечения групп train/validation/test. Техническая валидность файла не подтверждает семантическую корректность подписи.

## API

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | `/api/health` | состояние API |
| GET | `/api/overview` | сводная статистика |
| GET | `/api/materials` | каталог с пагинацией и фильтрами |
| GET | `/api/materials/{sample_id}` | карточка материала |
| GET | `/api/materials/{sample_id}/image` | изображение материала |
| GET | `/api/search/text?q=...` | поиск по тексту |
| POST | `/api/search/image` | поиск по загруженному изображению |
| POST | `/api/classify/image` | классификация изображения |
| GET | `/api/materials/{sample_id}/similar` | похожие материалы |
| POST | `/api/collection/start` | запуск сбора |
| GET | `/api/jobs` | фоновые задачи |
| POST | `/api/classification/catalog` | Zero-shot классификация каталога |
| GET | `/api/analytics/classification` | аналитика классификации |
| POST | `/api/dataset/export` | экспорт одобренных пар |

## Конфигурация

Настройки находятся в `.env`; полный шаблон – `.env.example`.

| Переменная | Назначение |
|---|---|
| `NASA_API_KEY` | ключ NASA API |
| `MONGODB_URI` | URI MongoDB |
| `MONGODB_DATABASE` | имя базы |
| `CLIP_MODEL_ID` | базовая модель CLIP |
| `CLIP_MODEL_VERSION` | идентификатор версии модели |
| `CLIP_ARTIFACT_PATH` | каталог весов модели |
| `DEVICE` | `auto`, `cpu` или `cuda` |
| `IMAGE_STORAGE_DIR` | постоянное хранилище изображений |
| `REQUEST_TIMEOUT` | тайм-аут HTTP |
| `MAX_DOWNLOADS_PER_RUN` | лимит загрузок за запуск |

## Проверка

```bash
python -m pytest -q
curl http://127.0.0.1:8000/api/health
curl "http://127.0.0.1:8000/api/materials?limit=5"
```

## Данные и безопасность

- `.env`, логи, кэш Python, виртуальные окружения и временные файлы не должны попадать в репозиторий;
- `data/` и `models/` могут содержать крупные локальные данные и артефакты, проверяйте их перед публикацией;
- резервируйте одновременно MongoDB и `data/storage/images/`;
- не публикуйте MongoDB без аутентификации и сетевых ограничений;
- сохраняйте сведения об источниках, авторах и лицензиях изображений.

## Документация

Содержание дополнительных документов находится в [`docs/README.md`](docs/README.md).
