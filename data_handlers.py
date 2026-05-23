# data_handlers.py
import pandas as pd
import numpy as np

def cargar_datos(ruta_archivo):
    """Cargar datos medidos desde CSV"""
    df = pd.read_csv(ruta_archivo)
    
    # Esperar columnas: tiempo, presión
    if len(df.columns) >= 2:
        tiempo = df.iloc[:, 0].values
        presion = df.iloc[:, 1].values
    else:
        raise ValueError("Archivo CSV debe tener al menos 2 columnas")
    
    return {'t': tiempo, 'p': presion}

def ajustar_modelo_manual(datos, modelo, parametros_iniciales):
    """Ajustar modelo a datos medidos manualmente"""
    # Implementar algoritmo de ajuste
    # (Levenberg-Marquardt, mínimos cuadrados, etc.)
    pass

def exportar_curvas(t_D, p_D, derivada, nombre_archivo):
    """Exportar curvas generadas a CSV"""
    df = pd.DataFrame({
        't_D': t_D,
        'p_D': p_D,
        'derivada': derivada
    })
    df.to_csv(nombre_archivo, index=False)