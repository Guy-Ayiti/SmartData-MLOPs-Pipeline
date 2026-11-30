"""
generar_preprocesamiento.py — Guarda los parámetros de preprocesamiento del pipeline (Tema 4).

El modelo se entrenó con variables winsorizadas y estandarizadas (*_std).
La API debe transformar cada cliente EXACTAMENTE igual, así que necesita:
  - los límites de winsorización (percentiles 5-95 del dataset crudo)
  - la media y desviación estándar usadas por StandardScaler
  - los pesos de Score_retrasos

Uso (desde Unidad05/):
    python generar_preprocesamiento.py ../Unidad04

Salida:
    artifacts/preprocesamiento.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

# Mismas columnas que estandariza pipeline/features.py
COLUMNAS_ESCALAR = [
    'Prct_uso_tc', 'Prct_deuda_vs_ingresos', 'Mto_ingreso_mensual',
    'Edad', 'Nro_prestao_retrasados', 'Score_retrasos',
]


def main(dir_pipeline: str) -> None:
    base = Path(dir_pipeline)
    crudo = pd.read_csv(base / 'data' / 'df.csv', sep=';', decimal='.')
    limpio = pd.read_csv(base / 'artifacts' / 'data_clean.csv')

    # 1. Límites de winsorización (igual que pipeline/ingest.py)
    for col in C.COLUMNAS_NA_STRING:
        crudo[col] = pd.to_numeric(
            crudo[col].replace(['NA', 'na', 'Na', 'N/A'], np.nan), errors='coerce')
    winsor = {
        col: [float(crudo[col].quantile(C.P_WINSOR_LOW)),
              float(crudo[col].quantile(C.P_WINSOR_HIGH))]
        for col in C.COLUMNAS_WINSORIZAR
    }

    # 2. Media y desviación del StandardScaler (igual que pipeline/features.py)
    limpio['Score_retrasos'] = sum(limpio[c] * p for c, p in C.PESOS_RETRASOS.items())
    escalado = {
        col: {'media': float(limpio[col].mean()),
              'desv': float(limpio[col].std(ddof=0))}   # StandardScaler usa ddof=0
        for col in COLUMNAS_ESCALAR
    }

    params = {
        'winsorizacion': winsor,
        'pesos_retrasos': C.PESOS_RETRASOS,
        'estandarizacion': escalado,
    }
    salida = C.ARTIFACTS_DIR / 'preprocesamiento.json'
    with open(salida, 'w') as f:
        json.dump(params, f, indent=2)
    print(f'Parámetros guardados en {salida}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '../Unidad04')