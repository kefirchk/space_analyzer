# Документация Space Analyzer

Документы ниже содержат архитектурные решения, правила работы с данными и заметки по отдельным этапам. Часть файлов является исторической фиксацией этапа разработки, а не исчерпывающим описанием текущего кода.

## Архитектура и проект
- [Устав проекта](project_charter.md)
- [Обновление архитектуры](architecture_update.md)
- [План этапов 1–2](project_plan_stage1_2.md)
- [Аудит архива](archive_audit.md)

## Источники и сбор
- [Заметки по NASA API](nasa_api_notes.md)
- [Заметки по API источников](source_api_notes.md)
- [Правила отбора данных](data_selection_rules.md)

## Реализация
- [Zero-shot интерфейс](stage2_zero_shot_ui.md)
- [Подготовка CLIP-датасета](stage3_clip_dataset.md)
- [MongoDB и файловое хранилище](stage4_mongodb_storage.md)
- [Интеграция Colab, FastAPI и Streamlit](colab_fastapi_streamlit_integration.md)

- [Правила поддержки и разработки](maintenance.md)

Инструкции по установке, запуску, конфигурации и тестированию находятся в корневом [README.md](../README.md).
