.PHONY: install demo collect data weather train api app test docker

install:            ## installer les dépendances
	pip install -r requirements-dev.txt

demo:               ## tout le pipeline sur données synthétiques (sans attendre la collecte)
	python -m src.data.synthetic --stations 150 --days 42
	python -m src.data.load --raw-dir data/synthetic/raw
	python -m src.models.train --run-name demo-synthetique

collect:            ## collecte en continu toutes les 10 min (alternative à GitHub Actions)
	python -m collector.collect --loop 600

data:               ## instantanés bruts -> série horaire
	python -m src.data.load --raw-dir data/raw

weather:            ## météo Open-Meteo sur la période collectée
	python -m src.data.weather --start $$(ls data/raw/status | head -1)

train:              ## entraîner et évaluer les modèles
	python -m src.models.train

api:                ## lancer l'API sur http://localhost:8000/docs
	uvicorn api.main:app --reload

app:                ## lancer le dashboard sur http://localhost:8501
	streamlit run app/streamlit_app.py

test:
	VELIB_OFFLINE=1 pytest -q

docker:
	docker compose up --build
