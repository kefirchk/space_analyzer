"""Streamlit frontend entrypoint."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from backend.app.core.config import settings

st.set_page_config(page_title="Космический анализатор", layout="wide")
st.title("Мультимодальный анализ астрономических материалов")
st.caption("Интерфейс MVP. Подключение NASA API, MongoDB и CLIP будет реализовано по этапам.")

left, right = st.columns(2)
with left:
    st.subheader("Текущая конфигурация")
    st.write("**Источник:** NASA Image and Video Library")
    st.write(f"**CLIP:** `{settings.clip_model_id}`")
    st.write(f"**MongoDB database:** `{settings.mongodb_database}`")
with right:
    st.subheader("Следующий этап")
    st.info("Реализовать сбор материалов из NASA API, загрузку изображений и сохранение метаданных в MongoDB.")
