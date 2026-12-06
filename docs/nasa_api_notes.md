# Примечания к NASA API

Актуальные сведения по NASA Image and Video Library и NASA APOD вынесены в общий документ [`source_api_notes.md`](source_api_notes.md), где также описан третий источник ESA/Hubble. Скрипты сбора теперь формируют единую схему записи для всех трёх источников.

Важные детали:

- NASA Image and Video Library: `/search` для поиска и `/asset/{nasa_id}` для получения manifest файлов.
- APOD Basic: `https://science.nasa.gov/wp-json/wp/v2/apod-basic`; для изображения используется `hdurl`, не `url`/`permalink`.
- ESA/Hubble: HTML Advanced Search и отдельные HTML-страницы; JSON API не предполагается.

Запуск: `python scripts/collect_multisource_samples.py`.
