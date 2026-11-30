"""
api/predictor.py — Carga el modelo.pkl y ejecuta predicciones.
El modelo se carga UNA sola vez al arrancar la API (startup event).
Las predicciones subsecuentes no vuelven a leer el disco.
"""
import pickle, json, logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Rutas absolutas a partir de la carpeta del proyecto (funciona desde cualquier
# directorio: uvicorn, pytest o dentro del contenedor en /app)
BASE_DIR      = Path(__file__).resolve().parent.parent
MODEL_PATH    = BASE_DIR / 'artifacts' / 'modelo.pkl'
METRICS_PATH  = BASE_DIR / 'artifacts' / 'metrics.json'
FEATURES_PATH = BASE_DIR / 'artifacts' / 'features.csv'
PREPRO_PATH   = BASE_DIR / 'artifacts' / 'preprocesamiento.json'   # generar_preprocesamiento.py

# Umbrales de decisión
UMBRAL_RECHAZAR = 0.60   # score >= 0.60 -> RECHAZAR
UMBRAL_REVISAR  = 0.40   # score >= 0.40 -> REVISAR


class Predictor:
    """Singleton que encapsula la lógica de predicción."""

    def __init__(self):
        self.modelo         = None
        self.metricas       = {}
        self.features_orden = []
        self.prepro         = {}

    def cargar(self) -> None:
        """Carga modelo y metadatos desde disco. Llamar UNA vez en startup."""
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f'Modelo no encontrado: {MODEL_PATH}. '
                f'Ejecuta primero: python run_pipeline.py'
            )

        with open(MODEL_PATH, 'rb') as f:
            self.modelo = pickle.load(f)

        # Parámetros de preprocesamiento del pipeline (winsorización + StandardScaler).
        # Sin ellos las variables *_std no se pueden calcular y el modelo predice mal.
        if not PREPRO_PATH.exists():
            raise FileNotFoundError(
                f'No se encontró {PREPRO_PATH}. '
                f'Ejecuta primero: python generar_preprocesamiento.py ../Unidad04'
            )
        with open(PREPRO_PATH) as f:
            self.prepro = json.load(f)

        if METRICS_PATH.exists():
            with open(METRICS_PATH) as f:
                self.metricas = json.load(f)

        # Orden de features del entrenamiento
        if FEATURES_PATH.exists():
            df_feat = pd.read_csv(FEATURES_PATH, nrows=0)
            excluir = ['Default', 'ID']
            self.features_orden = [c for c in df_feat.columns if c not in excluir]

        log.info('Modelo cargado: %s', type(self.modelo).__name__)
        log.info('Features en orden: %s...', self.features_orden[:3])

    def predecir(self, datos: dict) -> dict:
        """Recibe dict con los campos del cliente y retorna la predicción."""
        if self.modelo is None:
            raise RuntimeError('Modelo no cargado. Llama a cargar() primero.')

        datos = dict(datos)

        # 1. Winsorización: mismos límites (percentiles 5-95) que pipeline/ingest.py
        for col, (lo, hi) in self.prepro['winsorizacion'].items():
            datos[col] = min(max(float(datos[col]), lo), hi)

        # 2. Feature derivada: mismos pesos que pipeline/features.py
        datos['Score_retrasos'] = sum(
            datos[col] * peso for col, peso in self.prepro['pesos_retrasos'].items())

        # 3. Estandarización: misma media/desviación del StandardScaler del pipeline
        for col, p in self.prepro['estandarizacion'].items():
            datos[f'{col}_std'] = (datos[col] - p['media']) / p['desv']

        # 4. DataFrame con las columnas en el orden del entrenamiento
        faltantes = [k for k in self.features_orden if k not in datos]
        if faltantes:
            raise ValueError(f'Faltan features para el modelo: {faltantes}')
        X = pd.DataFrame([{k: datos[k] for k in self.features_orden}])

        # Score de riesgo (probabilidad de default). Se redondea ANTES de decidir
        # para que la decisión sea coherente con el score que devuelve la API.
        proba = round(float(self.modelo.predict_proba(X)[0][1]), 4)

        # Lógica de decisión basada en umbrales
        if proba >= UMBRAL_RECHAZAR:
            decision     = 'RECHAZAR'
            nivel_riesgo = 'MUY ALTO' if proba >= 0.80 else 'ALTO'
        elif proba >= UMBRAL_REVISAR:
            decision     = 'REVISAR'
            nivel_riesgo = 'MODERADO'
        else:
            decision     = 'APROBAR'
            nivel_riesgo = 'BAJO'

        return {
            'score_riesgo':         proba,
            'decision':             decision,
            'nivel_riesgo':         nivel_riesgo,
            'probabilidad_default': proba,
            'umbral_usado':         UMBRAL_RECHAZAR,
            'modelo':               type(self.modelo).__name__,
        }


# Instancia global — singleton
predictor = Predictor()