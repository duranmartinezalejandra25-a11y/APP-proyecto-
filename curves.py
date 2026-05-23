

# curves.py
import numpy as np
from models import stehfest_inversion_robusta
def calcular_derivada_log(t_D, p_D):
    """
    Derivada robusta - evita log(0) y valores negativos
    """
    n = len(t_D)
    derivada = np.zeros(n)

    for i in range(1, n-1):
        # Verificar que los valores sean positivos
        if (p_D[i-1] > 1e-10 and p_D[i] > 1e-10 and p_D[i+1] > 1e-10 and
            t_D[i-1] > 1e-10 and t_D[i] > 1e-10 and t_D[i+1] > 1e-10):

            # Usar diferencias finitas en escala log-log
            dlogt = np.log(t_D[i+1]) - np.log(t_D[i-1])
            dlogp = np.log(p_D[i+1]) - np.log(p_D[i-1])

            if abs(dlogt) > 1e-10:
                derivada[i] = p_D[i] * dlogp / dlogt

    # Puntos de borde
    if n > 1 and p_D[0] > 1e-10 and p_D[1] > 1e-10 and t_D[0] > 1e-10 and t_D[1] > 1e-10:
        dlogt = np.log(t_D[1]) - np.log(t_D[0])
        dlogp = np.log(p_D[1]) - np.log(p_D[0])
        if abs(dlogt) > 1e-10:
            derivada[0] = p_D[0] * dlogp / dlogt

    if n > 1 and p_D[-1] > 1e-10 and p_D[-2] > 1e-10 and t_D[-1] > 1e-10 and t_D[-2] > 1e-10:
        dlogt = np.log(t_D[-1]) - np.log(t_D[-2])
        dlogp = np.log(p_D[-1]) - np.log(p_D[-2])
        if abs(dlogt) > 1e-10:
            derivada[-1] = p_D[-1] * dlogp / dlogt

    return derivada

def generar_curva_tipo(modelo_laplace, t_D_values, N=8):
    """
    Genera curva tipo con filtrado de valores inválidos
    """
    p_D_values = []

    for t_D in t_D_values:
        p_D = stehfest_inversion_robusta(modelo_laplace, t_D, N)
        p_D_values.append(p_D)

    p_D_array = np.array(p_D_values)

    # Filtrar valores inválidos
    mask_valido = (p_D_array > 1e-6) & (p_D_array < 1e6) & np.isfinite(p_D_array)

    if np.sum(mask_valido) < 5:  # Muy pocos puntos válidos
        return np.array([]), np.array([]), np.array([])

    t_D_valido = t_D_values[mask_valido]
    p_D_valido = p_D_array[mask_valido]

    # Calcular derivada solo para puntos válidos
    derivada_valida = calcular_derivada_log(t_D_valido, p_D_valido)

    return t_D_valido, p_D_valido, derivada_valida