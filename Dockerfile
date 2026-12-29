# Image Docker COMPASS (Streamlit + PyTorch DistilBERT)
# Compatible exécution locale et Hugging Face Spaces (port 7860 ou 8501).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=8501

WORKDIR /app

# Dépendances Python figées (mêmes versions que l'environnement de référence)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Code applicatif, modules source et poids locaux (si présents)
COPY src/ ./src/
COPY app/ ./app/
COPY docs/ ./docs/
COPY models/ ./models/

# Utilisateur non-root (bonne pratique sécurité + compatible HF Spaces)
RUN useradd -m -u 1000 compass && chown -R compass:compass /app
USER compass

EXPOSE 8501

CMD ["sh", "-c", "streamlit run app/app.py --server.port=${PORT} --server.address=0.0.0.0"]
