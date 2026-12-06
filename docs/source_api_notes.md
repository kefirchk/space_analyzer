# Источники данных: API и извлечение

## 1. NASA Image and Video Library

- Базовый адрес API: `https://images-api.nasa.gov`
- Поиск: `GET /search?q=galaxy&media_type=image&page=1&page_size=10`
- Manifest файлов: `GET /asset/{nasa_id}`
- Метаданные: `GET /metadata/{nasa_id}`
- Ключ для обычных поисковых запросов не требуется.

В поисковой выдаче нужные поля находятся в `collection.items[*].data[0]`: `nasa_id`, `title`, `description`, `date_created`, `keywords`, `media_type`. В `collection.items[*].links` обычно есть ссылка `rel=preview` на страницу материала. Ссылки на файлы для скачивания находятся в asset manifest. Нужно выбирать именно растровый файл, а не `metadata.json`, видео или FITS-файл, который Pillow не сможет открыть в текущем конвейере.

Сохраняем исходный JSON поиска, запись материала и manifest. Файл проверяется Pillow; URL и расширение файла сами по себе не подтверждают, что скачано изображение.

Документация: https://images.nasa.gov/docs/images.nasa.gov_api_docs.pdf

## 2. NASA APOD Basic

- Текущий endpoint: `https://science.nasa.gov/wp-json/wp/v2/apod-basic`
- Пример: `GET ?page=1&per_page=5`
- Максимальный `per_page`: 25.
- Ключ API для нового APOD Basic endpoint не требуется.

Поля: `date`, `post_id`, `title`, `permalink`, `media_type`, `explanation`, `hdurl`, `basic_html`, `basic_html_url`, `credit`, `copyright`, `alt`.

Критически важно: `url`/`permalink` ведут на страницу публикации. Для скачивания картинки используется `hdurl`. Если `hdurl` пуст, можно проверить HTML-представление, но нельзя скачивать страницу публикации как изображение. Записи с `media_type` не равным `image` пропускаются.

Начиная с 10 сентября 2026 NASA перенаправляет старый APOD API на WordPress endpoint; согласно сообщению NASA, legacy endpoint будет выведен из эксплуатации 1 декабря 2026 года. Поэтому проект использует APOD Basic напрямую.

Документация NASA: https://api.nasa.gov/assets/files/apod/APOD-APIs-and-RSS-info.pdf

## 3. ESA/Hubble

- Advanced Search: `https://esahubble.org/images/search/`
- Наблюдаемый HTML-маршрут поиска: `https://esahubble.org/images/archive/search/?subject_name=Orion+Nebula`
- RSS-лента: `https://esahubble.org/images/feed/` (сервер может вернуть `application/rss+xml`, а не HTML).
- Результаты ведут на страницы вида `https://esahubble.org/images/{image_id}/`.

У ESA/Hubble не предполагается документированный публичный JSON API. Collector использует `requests` и BeautifulSoup: принимает HTML или RSS/Atom XML, извлекает ссылки на страницы материалов, затем открывает страницы материалов и ищет заголовок, Image Description, Credit, Release date, Type, Category и ссылки на JPEG/PNG варианты изображения. Если используется общая RSS-лента, записи дополнительно фильтруются по ключевому слову в заголовке/описании/категориях. Сохраняются копии исходного поиска и страниц материалов.

Сайт допускает использование большинства изображений и текстов ESA/Hubble по CC BY 4.0 при соблюдении условий атрибуции. Полный credit конкретного изображения необходимо сохранять и показывать. Не следует удалять его или заменять общим текстом `ESA/Hubble`, если источник указывает более длинную строку.

Фильтруем типы ресурсов: в пробную выборку включаем `Observation`, `Photographic` и при необходимости `Planetary`; исключаем `Artwork`, `Collage`, `Simulation`, `Chart`. Если тип не удалось извлечь, запись получает флаг ручной проверки.

Документация сайта: https://esahubble.org/images/search/
Условия использования: https://esahubble.org/public/copyright/

## 4. Общие правила

1. Не приравнивать страницу публикации к прямому файлу изображения.
2. Проверять реальный бинарный файл через Pillow.
3. Хранить raw-ответы раздельно от нормализованной записи.
4. Сохранять исходный `source`, `source_id`, URL и credit.
5. Не считать пару качественной автоматически. Соответствие описания изображению проверяется человеком.
6. Не удалять повторы автоматически на этапе исследования; отмечать их для анализа источников.


### ESA/Hubble: поиск изображений

Для сбора используются тематические постраничные HTML-архивы: `https://esahubble.org/images/archive/category/galaxies/page/{page}/`, `.../nebulae/page/{page}/` и `.../starclusters/page/{page}/`. Это реальные категории архива ESA/Hubble. Предыдущая версия использовала общий маршрут `/images/archive/search/page/{page}/` без параметров расширенного поиска; он мог возвращать слишком мало ссылок. Теперь сборщик выбирает категорию по ключевому слову и дополнительно проверяет детальные страницы по заголовку, описанию и категории, учитывая варианты `galaxy/galaxies`, `nebula/nebulae` и связанные типы звёздных скоплений. RSS/Atom остаётся резервным входным форматом.
