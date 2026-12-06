"""Streamlit UI for the FastAPI-backed Space Analyzer."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
API_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = httpx.Timeout(90.0, connect=10.0)

st.set_page_config(page_title="Space Analyzer", layout="wide")
st.title("Space Analyzer")
st.caption("Каталог астрономических изображений и мультимодальный поиск на основе CLIP")


def api_get(path: str, **params):
    response = httpx.get(f"{API_URL}{path}", params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def api_upload(path: str, uploaded, **params):
    response = httpx.post(
        f"{API_URL}{path}",
        params=params,
        files={
            "file": (
                uploaded.name,
                uploaded.getvalue(),
                uploaded.type or "application/octet-stream",
            )
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def show_results(results: list[dict]):
    if not results:
        st.info("Подходящих материалов не найдено.")
        return
    for item in results:
        with st.container(border=True):
            left, right = st.columns([1, 3])
            with left:
                image = item.get("image") or {}
                path = image.get("storage_path") or image.get("local_path")
                if path:
                    candidate = Path(path)
                    if not candidate.is_absolute():
                        candidate = PROJECT_ROOT / candidate
                    if candidate.is_file():
                        st.image(str(candidate), use_container_width=True)
                    else:
                        st.caption("Локальный файл недоступен")
            with right:
                st.markdown(f"**{item.get('title') or item.get('sample_id')}**")
                st.caption(
                    f"Источник: {item.get('source') or 'не указан'} · Дата: {item.get('date') or 'не указана'}"
                )
                st.write((item.get("description") or "Описание отсутствует")[:900])
                st.metric("Сходство", f"{float(item.get('score', 0)):.4f}")
                if item.get("source_page_url"):
                    st.markdown(f"[Открыть источник]({item['source_page_url']})")


try:
    health = api_get("/api/health")
    model_info = api_get("/api/model/status")
    st.success("FastAPI доступен")
    c1, c2, c3 = st.columns(3)
    c1.metric("API", health.get("status", "unknown"))
    c2.metric("Версия модели", model_info.get("configured_model_version", "unknown"))
    c3.metric(
        "Дообученные веса", "Найдены" if model_info.get("artifact_available") else "Не найдены"
    )
    if not model_info.get("artifact_available"):
        st.warning(
            "Дообученные веса пока не найдены. Проверьте CLIP_ARTIFACT_PATH в .env и распакуйте экспорт из Colab."
        )
except (httpx.HTTPError, ValueError) as exc:
    st.error(f"Не удалось подключиться к FastAPI ({API_URL}): {exc}")
    st.stop()

tabs = st.tabs(["Каталог", "Поиск по тексту", "Поиск по изображению", "Zero-shot классификация"])

with tabs[0]:
    try:
        overview = api_get("/api/overview")
        a, b, c, d = st.columns(4)
        a.metric("Материалов", overview.get("materials", 0))
        b.metric("Обработанных изображений", overview.get("processed_images", 0))
        c.metric("Эмбеддингов", overview.get("embeddings", 0))
        b2 = overview.get("mongodb", {})
        d.metric("MongoDB", "Доступна" if b2.get("ok") else "Недоступна")
        sources = overview.get("sources") or {}
        if sources:
            st.plotly_chart(
                px.bar(
                    pd.DataFrame([{"Источник": k, "Материалов": v} for k, v in sources.items()]),
                    x="Источник",
                    y="Материалов",
                    title="Материалы по источникам",
                ),
                use_container_width=True,
            )
        payload = api_get("/api/materials", limit=100)
        records = payload.get("records", [])
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Источник": x.get("source"),
                        "Заголовок": x.get("title"),
                        "Дата": x.get("date"),
                        "ID": x.get("sample_id"),
                    }
                    for x in records
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    except (httpx.HTTPError, ValueError) as exc:
        st.error(f"Ошибка загрузки каталога: {exc}")

with tabs[1]:
    query = st.text_input(
        "Текстовый запрос", placeholder="Например: a spiral galaxy with bright central bulge"
    )
    limit = st.slider("Количество результатов", 1, 30, 10, key="text_limit")
    if st.button("Найти изображения", type="primary", key="text_search"):
        if not query.strip():
            st.warning("Введите поисковый запрос.")
        else:
            try:
                with st.spinner("Вычисление текстового эмбеддинга и поиск..."):
                    result = api_get("/api/search/text", q=query, limit=limit)
                st.caption(
                    f"Модель: {result.get('model_id')} · Версия: {result.get('model_version')}"
                )
                show_results(result.get("results", []))
            except httpx.HTTPStatusError as exc:
                st.error(exc.response.text)
            except httpx.HTTPError as exc:
                st.error(str(exc))

with tabs[2]:
    uploaded_image = st.file_uploader(
        "Загрузите изображение", type=["jpg", "jpeg", "png", "webp"], key="similar_image"
    )
    limit = st.slider("Количество похожих изображений", 1, 30, 10, key="image_limit")
    if uploaded_image:
        st.image(uploaded_image, caption="Запрос", width=280)
    if st.button("Найти похожие изображения", type="primary", key="image_search"):
        if not uploaded_image:
            st.warning("Сначала загрузите изображение.")
        else:
            try:
                with st.spinner("Вычисление эмбеддинга изображения и поиск..."):
                    result = api_upload("/api/search/image", uploaded_image, limit=limit)
                st.caption(
                    f"Модель: {result.get('model_id')} · Версия: {result.get('model_version')}"
                )
                show_results(result.get("results", []))
            except httpx.HTTPStatusError as exc:
                st.error(exc.response.text)
            except httpx.HTTPError as exc:
                st.error(str(exc))

with tabs[3]:
    class_image = st.file_uploader(
        "Изображение для классификации", type=["jpg", "jpeg", "png", "webp"], key="class_image"
    )
    top_k = st.slider("Количество предполагаемых классов", 1, 10, 5, key="class_topk")
    if class_image:
        st.image(class_image, caption="Изображение для классификации", width=280)
    if st.button("Классифицировать", type="primary", key="classify"):
        if not class_image:
            st.warning("Сначала загрузите изображение.")
        else:
            try:
                with st.spinner("Сравнение изображения с текстовыми описаниями классов..."):
                    result = api_upload("/api/classify/image", class_image, top_k=top_k)
                st.caption(
                    f"Модель: {result.get('model_id')} · Версия: {result.get('model_version')}"
                )
                st.info(result.get("warning", ""))
                frame = pd.DataFrame(result.get("results", []))
                if not frame.empty:
                    frame["score"] = frame["score"].map(lambda x: f"{x:.1%}")
                    st.dataframe(
                        frame.rename(
                            columns={
                                "label": "Класс",
                                "score": "Относительный score",
                                "similarity": "Косинусное сходство",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
            except httpx.HTTPStatusError as exc:
                st.error(exc.response.text)
            except httpx.HTTPError as exc:
                st.error(str(exc))
