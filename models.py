# models.py
import numpy as np
import math
from scipy.special import k0, k1,i0,i1

def stehfest_coefficients(N):
    """Calcular coeficientes de Stehfest"""
    V = []
    n = N // 2
    for j in range(1, N + 1):
        s = 0
        for k in range(int((j + 1) / 2), min(j, n) + 1):
            num = k**n * math.factorial(2 * k)
            den = math.factorial(n - k) * math.factorial(k) * math.factorial(k - 1) * \
                  math.factorial(j - k) * math.factorial(2 * k - j)
            s += num / den
        Vj = s * ((-1)**(j + n))
        V.append(Vj)
    return V

def stehfest_inversion_robusta(F, t, N=8):
    """Inversión de Stehfest - Versión robusta"""
    if t <= 1e-10:
        return 0.0
    
    try:
        V = stehfest_coefficients(N)
        ln2 = math.log(2)
        f = 0.0
        
        for j in range(1, N + 1):
            s = j * ln2 / t
            F_val = F(s)
            if np.isnan(F_val) or not np.isfinite(F_val):
                F_val = 0.0
            f += V[j - 1] * F_val
        
        result = (ln2 / t) * f
        return max(0.0, result) if np.isfinite(result) else 0.0
    except Exception:
        return 0.0

# Modelos en espacio de Laplace (según ANEXO A)
def P_D_linea_fuente_laplace(Z, rD=1.0):
    """Ec. (A.18): Línea fuente"""
    if Z <= 1e-12:
        return 0.0
    sqrtZ = np.sqrt(Z)
    return k0(rD * sqrtZ) / Z

def P_D_infinito_laplace(Z, CD=1000, S=0):
    """Ec. (A.26): Infinito + almacenamiento + daño"""
    if Z <= 1e-12:
        return 0.0
    sqrtZ = np.sqrt(Z)
    numerador = k0(sqrtZ) + S * sqrtZ * k1(sqrtZ)
    denominador = Z**1.5 * (k1(sqrtZ) + CD * sqrtZ * k0(sqrtZ) + S * CD * Z * k1(sqrtZ))
    return numerador / denominador


def P_D_estacionario_laplace(Z, CD=1000, S=0, reD=10):
    """Yacimiento estacionario con almacenamiento y daño"""
    if Z <= 1e-12:
        return 0.0
    
    sqrtZ = np.sqrt(Z)
    
    # Componentes según ANEXO A
    I0_reD = i0(reD * sqrtZ)
    K0_reD = k0(reD * sqrtZ)
    I0_1 = i0(sqrtZ)
    K0_1 = k0(sqrtZ)
    I1_1 = i1(sqrtZ)
    K1_1 = k1(sqrtZ)
    
    # Denominador D (Ec. A.33)
    D = ((CD * S * Z + 1) * (I0_reD * K1_1 + I1_1 * K0_reD) +
         CD * sqrtZ * (I0_reD * K0_1 - I0_1 * K0_reD))
    
    # Numerador (Ec. A.34)
    W = I1_1 * K0_reD + I0_reD * K1_1
    numerador = (I0_reD * K0_1 - I0_1 * K0_reD + S * sqrtZ * W)
    
    return numerador / (Z**1.5 * D)

def P_D_pseudoestacionario_laplace(Z, CD=1000, S=0, reD=10):
    """Yacimiento pseudo-estacionario con almacenamiento y daño"""
    if Z <= 1e-12:
        return 0.0
    
    sqrtZ = np.sqrt(Z)
    
    # Componentes según ANEXO A
    I0_1 = i0(sqrtZ)
    K0_1 = k0(sqrtZ)
    I1_1 = i1(sqrtZ)
    K1_1 = k1(sqrtZ)
    I1_reD = i1(reD * sqrtZ)
    K1_reD = k1(reD * sqrtZ)
    
    # Denominador D (Ec. A.43)
    D = ((CD * S * Z + 1) * (I1_reD * K1_1 - I1_1 * K1_reD) +
         CD * sqrtZ * (I0_1 * K1_reD + I1_reD * K0_1))
    
    # Numerador (Ec. A.42)
    W = I1_reD * K1_1 - I1_1 * K1_reD
    numerador = (I1_reD * K0_1 + I0_1 * K1_reD + S * sqrtZ * W)
    
    return numerador / (Z**1.5 * D)