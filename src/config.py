"""Paramètres et chemins partagés par tout le projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

TIMEZONE = "Europe/Paris"
PARIS_LAT, PARIS_LON = 48.8566, 2.3522

HORIZONS = [1, 3, 24]          # horizons de prévision, en heures
TEST_DAYS = 7                  # la dernière semaine sert de jeu de test
N_CLUSTERS = 4                 # nombre de profils de stations
EMPTY_THRESHOLD = 1            # une station est "vide" si elle a <= 1 vélo
MAX_FFILL_HOURS = 2            # trous de collecte comblés jusqu'à 2 h
