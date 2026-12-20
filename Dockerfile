FROM python:3.11-slim

# libgomp1 est nécessaire à LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY app ./app
COPY .streamlit ./.streamlit
# les modèles, les données traitées et les rapports sont montés en volume (voir docker-compose.yml)
# ou copiés ici pour un déploiement autonome.

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
