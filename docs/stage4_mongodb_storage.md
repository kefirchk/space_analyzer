# Этап 4. MongoDB и файловое хранилище

## 1. Принятое архитектурное решение

Используется MongoDB с базой `space_analyzer` и пятью прикладными коллекциями:

- `raw_materials` — исходные ответы NASA/ESA (JSON/HTML), тип исходного payload и ссылка на исходный файл;
- `materials` — нормализованные записи по общей схеме `AstronomyAsset`;
- `embeddings` — вектор, либо путь к внешнему файлу с векторами, модель, версия, размерность и модальность;
- `feedback` — пользовательские решения `accepted`, `rejected`, `needs_review`, комментарии и метки;
- `model_versions` — конфигурация версии модели, статус, метрики и расположение артефакта.

Бинарные изображения хранятся отдельно в локальном каталоге `data/storage/images/`. MongoDB содержит относительный путь и метаданные, но не байты файла. Это подходит для текущего локального учебного проекта: исходные изображения и база резервируются отдельно, документы не раздуваются бинарными вложениями. GridFS намеренно не используется. MongoDB рекомендует GridFS, в частности, для файлов больше лимита BSON-документа 16 MiB; для текущей архитектуры проще хранить файлы на диске и ссылаться на них из MongoDB. См. [MongoDB GridFS](https://www.mongodb.com/docs/manual/core/gridfs/).

Файлы в управляемом каталоге адресуются по SHA-256: одинаковые бинарные файлы занимают одно место. Исходные файлы сборщиков в `data/raw/` не удаляются.

## 2. Уникальные ключи и индексы

| Коллекция | Уникальный ключ | Дополнительные индексы |
|---|---|---|
| `raw_materials` | `(source, source_id, payload_type)` | источник и дата сохранения |
| `materials` | `sample_id`; `(source, source_id)` | источник/дата, полнотекстовый индекс по title/description/keywords |
| `embeddings` | `(sample_id, model_name, model_version, modality)` | модель и версия |
| `feedback` | отдельный `_id` MongoDB | материал/дата, reviewer/дата |
| `model_versions` | `(model_name, version)` | дата создания |

Повторная загрузка исходного материала выполняет upsert, а не вставку второго документа. Повторный импорт нормализованной записи также использует пару `source + source_id` и не создаёт дубль.

## 3. Запуск MongoDB через Docker Desktop

Установи и запусти Docker Desktop. Из корня `space_analyzer` выполни:

```powershell
docker compose up -d mongodb
docker compose ps
```

Compose использует официальный образ MongoDB Community Server 8.0 (UBI 9 slim) и постоянный Docker volume `mongodb_data`. При остановке контейнера данные сохраняются.

Проверка готовности:

```powershell
docker exec -it space-analyzer-mongodb mongosh --eval "db.adminCommand('ping')"
```

Для локальной разработки в `.env` должны быть значения:

```dotenv
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DATABASE=space_analyzer
IMAGE_STORAGE_DIR=data/storage/images
```

Если `.env` ещё не создан, скопируй `.env.example` в `.env`. Не публикуй локальный MongoDB-порт в недоверенную сеть: compose-конфигурация предназначена для разработки на одном компьютере и не включает аутентификацию.

## 4. Инициализация и импорт уже собранных материалов

Создание коллекций и индексов:

```powershell
python scripts/init_mongodb.py
```

Импорт текущего `data/processed/space_samples.json`, связанных исходных JSON/HTML и изображений в локальное управляемое хранилище:

```powershell
python scripts/sync_samples_to_mongodb.py
```

Для пробного импорта только первых двух материалов:

```powershell
python scripts/sync_samples_to_mongodb.py --limit 2
```

Отчёт сохраняется в `data/processed/mongodb_sync_report.json`. После успешного импорта повторный запуск скрипта безопасен с точки зрения уникальных ключей: повторных документов не появляется, но существующие записи могут быть обновлены актуальными полями.

## 5. Быстрая проверка коллекций

```powershell
docker exec -it space-analyzer-mongodb mongosh
```

В консоли MongoDB:

```javascript
use space_analyzer
db.raw_materials.countDocuments({})
db.materials.countDocuments({})
db.embeddings.countDocuments({})
db.feedback.countDocuments({})
db.model_versions.countDocuments({})
db.materials.findOne({}, {title: 1, source: 1, source_id: 1, image: 1})
```

Для текущего сбора из 26 материалов ожидается до 26 документов в `materials`; число `raw_materials` может быть больше, поскольку у одного материала NASA могут быть отдельные raw record и manifest. Коллекции `embeddings`, `feedback` и `model_versions` могут оставаться пустыми до реализации следующих этапов.

## 6. Программные операции

Класс `backend.app.database.mongo.MongoRepository` предоставляет:

- raw: `upsert_raw_material`, `get_raw_material`, `list_raw_materials`;
- materials: `upsert_material`, `get_material`, `list_materials`, `search_materials`, `update_material`, `delete_material`;
- embeddings: `upsert_embedding`, `get_embeddings`;
- feedback: `add_feedback`, `list_feedback`, `update_feedback`;
- versions: `upsert_model_version`, `get_model_version`, `list_model_versions`.

Подключение не создаётся при импорте модуля. Вызов `MongoRepository.connect()` открывает соединение, выполняет `ping` и создаёт индексы. Это упрощает тестирование и предотвращает попытки подключения в тестах, не требующих настоящей базы.

## 7. Ограничения и резервное копирование

- MongoDB и `data/storage/images/` — две части одного хранилища; резервировать нужно обе.
- Локальное файловое хранилище рассчитано на один экземпляр приложения/общую файловую систему. При переносе на несколько серверов лучше перейти на S3-совместимое объектное хранилище или GridFS.
- Удаление документа из `materials` автоматически не удаляет бинарный файл: один файл может использоваться несколькими материалами. Нужна отдельная процедура garbage collection по ссылкам и SHA-256.
- Коллекция `embeddings` хранит небольшие векторы непосредственно в документе, но для больших матриц допускается `vector_path`. Векторный индекс и similarity search будут добавляться на этапе поиска/анализа.
- Docker Compose настроен для локальной разработки без пароля. Для внешнего доступа требуется включить аутентификацию, ограничить сеть и хранить секреты вне репозитория.
