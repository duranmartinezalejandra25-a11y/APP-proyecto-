# gui.py
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from models import (
    stehfest_inversion_robusta,
    P_D_linea_fuente_laplace,
    P_D_infinito_laplace,
    P_D_estacionario_laplace,
    P_D_pseudoestacionario_laplace
)
from curves import generar_curva_tipo
from data_handlers import cargar_datos, ajustar_modelo_manual

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Ajuste Computarizado de Datos Medidos - Proyecto 2 CDY")
        self.root.geometry("1200x800")
        
        # Variables de entrada
        self.vars = self._crear_variables()
        
        # Crear interfaz
        self._crear_widgets()
        
        # Configurar gráfico
        self._configurar_grafico()
        
    def _crear_variables(self):
        """Crear variables Tkinter para entrada de datos"""
        return {
            'CD': tk.DoubleVar(value=1000.0),
            'S': tk.DoubleVar(value=5.0),
            'reD': tk.DoubleVar(value=10.0),
            'N': tk.IntVar(value=8),
            't_min': tk.DoubleVar(value=0.1),
            't_max': tk.DoubleVar(value=1e6),
            'puntos': tk.IntVar(value=200),
            'modelo': tk.StringVar(value="infinito"),
            'archivo_datos': tk.StringVar(),
        }
    
    def _crear_widgets(self):
        """Crear todos los widgets de la interfaz"""
        # Frame principal
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configurar grid
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # Panel izquierdo: Controles
        control_frame = ttk.LabelFrame(main_frame, text="Parámetros del Modelo", padding="10")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        self._crear_controles(control_frame)
        
        # Panel derecho: Gráfico
        graph_frame = ttk.LabelFrame(main_frame, text="Curvas Tipo", padding="10")
        graph_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self._crear_area_grafico(graph_frame)
        
        # Barra inferior: Botones de acción
        action_frame = ttk.Frame(main_frame)
        action_frame.grid(row=1, column=0, columnspan=2, pady=(10, 0), sticky=(tk.W, tk.E))
        
        self._crear_botones_accion(action_frame)
        
    def _crear_controles(self, parent):
        """Crear controles de entrada de parámetros"""
        row = 0
        
        # Selector de modelo
        ttk.Label(parent, text="Modelo:").grid(row=row, column=0, sticky=tk.W, pady=2)
        modelos = [
            ("Línea Fuente", "linea_fuente"),
            ("Infinito + CD + S", "infinito"),
            ("Estacionario + CD + S", "estacionario"),
            ("Pseudo-estacionario + CD + S", "pseudoestacionario")
        ]
        
        for i, (text, value) in enumerate(modelos):
            rb = ttk.Radiobutton(parent, text=text, variable=self.vars['modelo'],
                                value=value)
            rb.grid(row=row, column=i+1, sticky=tk.W, padx=5)
        row += 1
        
        # Separador
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, 
                                                       columnspan=4, pady=10, sticky=(tk.W, tk.E))
        row += 1
        
        # Parámetros básicos
        params = [
            ('CD (Coef. Almacenamiento):', 'CD', 0.1, 10000),
            ('S (Daño):', 'S', -10, 50),
            ('reD (Radio Externo):', 'reD', 2, 1000),
            ('N (Términos Stehfest):', 'N', 4, 16),
        ]
        
        for label_text, var_name, min_val, max_val in params:
            ttk.Label(parent, text=label_text).grid(row=row, column=0, sticky=tk.W, pady=2)
            if var_name == 'N':
                spin = ttk.Spinbox(parent, from_=min_val, to=max_val, 
                                  textvariable=self.vars[var_name], width=15)
            else:
                spin = ttk.Spinbox(parent, from_=min_val, to=max_val, 
                                  textvariable=self.vars[var_name], width=15, format="%.2f")
            spin.grid(row=row, column=1, sticky=tk.W, padx=5)
            row += 1
        
        # Rango de tiempo
        ttk.Label(parent, text="Rango t_D:").grid(row=row, column=0, sticky=tk.W, pady=2)
        row += 1
        
        ttk.Label(parent, text="Mín:").grid(row=row, column=0, sticky=tk.W)
        ttk.Entry(parent, textvariable=self.vars['t_min'], width=10).grid(row=row, column=1, sticky=tk.W)
        
        ttk.Label(parent, text="Máx:").grid(row=row, column=2, sticky=tk.W, padx=(10,0))
        ttk.Entry(parent, textvariable=self.vars['t_max'], width=10).grid(row=row, column=3, sticky=tk.W)
        row += 1
        
        ttk.Label(parent, text="Puntos:").grid(row=row, column=0, sticky=tk.W)
        ttk.Spinbox(parent, from_=50, to=1000, textvariable=self.vars['puntos'], 
                   width=10).grid(row=row, column=1, sticky=tk.W)
        row += 1
        
        # Frame para datos medidos
        data_frame = ttk.LabelFrame(parent, text="Datos Medidos", padding="5")
        data_frame.grid(row=row, column=0, columnspan=4, pady=(20,0), sticky=(tk.W, tk.E))
        
        ttk.Button(data_frame, text="Cargar Datos CSV", 
                  command=self.cargar_datos_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(data_frame, text="Ajustar Manualmente", 
                  command=self.ajustar_manual).pack(side=tk.LEFT, padx=5)
        
        # Mostrar archivo cargado
        self.lbl_archivo = ttk.Label(data_frame, text="No hay datos cargados")
        self.lbl_archivo.pack(side=tk.LEFT, padx=20)
        
    def _crear_area_grafico(self, parent):
        """Crear área para mostrar gráficos"""
        # Crear figura de matplotlib
        self.fig, self.ax = plt.subplots(figsize=(8,8 ))
        self.fig.patch.set_facecolor('#f0f0f0')
        
        # Configurar ejes
        self.ax.set_xlabel('t_D', fontsize=12)
        self.ax.set_ylabel('p_D, Derivada', fontsize=12)
        self.ax.set_title('Curvas Tipo - Ajuste de Modelos', fontsize=14)
        self.ax.grid(True, which="both", linestyle='--', alpha=0.7)
        self.ax.set_xscale('log')
        self.ax.set_yscale('log')
        
        # Crear canvas para Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Leyenda
        self.ax.legend(loc='best')
        
    def _configurar_grafico(self):
        """Configuración inicial del gráfico"""
        self.ax.clear()
        self.ax.set_xlabel('t_D', fontsize=12)
        self.ax.set_ylabel('p_D, Derivada', fontsize=12)
        self.ax.set_title('Curvas Tipo - Ajuste de Modelos', fontsize=14)
        self.ax.grid(True, which="both", linestyle='--', alpha=0.7)
        self.ax.set_xscale('log')
        self.ax.set_yscale('log')
        self.ax.set_xlim(0.1, 1e8)
        self.ax.set_ylim(1e-2, 1e3)
        
    def _crear_botones_accion(self, parent):
        """Crear botones de acción"""
        ttk.Button(parent, text="Generar Curva Tipo", 
                  command=self.generar_curva).pack(side=tk.LEFT, padx=5)
        ttk.Button(parent, text="Limpiar Gráfico", 
                  command=self.limpiar_grafico).pack(side=tk.LEFT, padx=5)
        ttk.Button(parent, text="Exportar Datos", 
                  command=self.exportar_datos).pack(side=tk.LEFT, padx=5)
        ttk.Button(parent, text="Validar con Asintóticas", 
                  command=self.validar_asintoticas).pack(side=tk.LEFT, padx=5)
        ttk.Button(parent, text="Ayuda", 
                  command=self.mostrar_ayuda).pack(side=tk.LEFT, padx=5)
        ttk.Button(parent, text="Salir", 
                  command=self.root.quit).pack(side=tk.RIGHT, padx=5)
    
    def generar_curva(self):
        """Generar curva tipo según los parámetros ingresados"""
        try:
            # Obtener parámetros
            modelo = self.vars['modelo'].get()
            CD = self.vars['CD'].get()
            S = self.vars['S'].get()
            reD = self.vars['reD'].get()
            N = self.vars['N'].get()
            t_min = self.vars['t_min'].get()
            t_max = self.vars['t_max'].get()
            puntos = self.vars['puntos'].get()
            
            # Generar tiempo adimensional
            t_D = np.logspace(np.log10(t_min), np.log10(t_max), puntos)
            
            # Seleccionar modelo
            if modelo == "linea_fuente":
                p_D_laplace = lambda Z: P_D_linea_fuente_laplace(Z)
                label = f"Línea Fuente"
            elif modelo == "infinito":
                p_D_laplace = lambda Z: P_D_infinito_laplace(Z, CD, S)
                label = f"Infinito (CD={CD}, S={S})"
            elif modelo == "estacionario":
                p_D_laplace = lambda Z: P_D_estacionario_laplace(Z, CD, S, reD)
                label = f"Estacionario (CD={CD}, S={S}, reD={reD})"
            else:  # pseudoestacionario
                p_D_laplace = lambda Z: P_D_pseudoestacionario_laplace(Z, CD, S, reD)
                label = f"Pseudo-estacionario (CD={CD}, S={S}, reD={reD})"
            
            # Generar curva
            t_D_vals, p_D_vals, deriv_vals = generar_curva_tipo(p_D_laplace, t_D, N)
            
            if len(t_D_vals) == 0:
                messagebox.showerror("Error", "No se pudo generar la curva. Verifique parámetros.")
                return
            
            # Plot
            self.ax.plot(t_D_vals, p_D_vals, '-', label=f'{label} - p_D', linewidth=2)
            self.ax.plot(t_D_vals, deriv_vals, '--', label=f'{label} - Derivada', linewidth=2)
            
            # Actualizar gráfico
            self.ax.legend(loc='best')
            self.canvas.draw()
            
            # Mostrar mensaje
            messagebox.showinfo("Éxito", f"Curva generada: {len(p_D_vals)} puntos válidos")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al generar curva: {str(e)}")
    
    def cargar_datos_csv(self):
        """Cargar datos medidos desde archivo CSV"""
        archivo = filedialog.askopenfilename(
            title="Seleccionar archivo CSV",
            filetypes=[("CSV files", "*.csv"), ("Todos los archivos", "*.*")]
        )
        
        if archivo:
            try:
                datos = cargar_datos(archivo)
                self.vars['archivo_datos'].set(archivo)
                self.lbl_archivo.config(text=f"Archivo: {archivo.split('/')[-1]}")
                
                # Plot datos en gráfico
                self.ax.plot(datos['t'], datos['p'], 'ko', label='Datos Medidos', 
                           markersize=4, alpha=0.7)
                self.canvas.draw()
                
                messagebox.showinfo("Éxito", f"Datos cargados: {len(datos['t'])} puntos")
            except Exception as e:
                messagebox.showerror("Error", f"Error al cargar datos: {str(e)}")
    
    def ajustar_manual(self):
        """Abrir ventana para ajuste manual de parámetros"""
        # Implementar ventana de ajuste manual
        messagebox.showinfo("Info", "Función de ajuste manual - En desarrollo")
    
    def limpiar_grafico(self):
        """Limpiar el gráfico"""
        self._configurar_grafico()
        self.canvas.draw()
    
    def exportar_datos(self):
        """Exportar datos de curvas generadas"""
        # Implementar exportación
        messagebox.showinfo("Info", "Función de exportación - En desarrollo")
    
    def validar_asintoticas(self):
        """Validar con aproximaciones asintóticas"""
        messagebox.showinfo("Info", "Validación asintótica - En desarrollo")
    
    def mostrar_ayuda(self):
        """Mostrar ayuda del programa"""
        ayuda_texto = """
        PROYECTO 2: AJUSTE COMPUTARIZADO DE DATOS
        
        Instrucciones:
        1. Seleccione el modelo de flujo
        2. Ingrese los parámetros (CD, S, reD, N)
        3. Defina el rango de t_D
        4. Haga clic en 'Generar Curva Tipo'
        5. Cargue datos medidos con 'Cargar Datos CSV'
        6. Ajuste manualmente los parámetros
        
        Modelos disponibles:
        - Línea fuente (yacimiento infinito)
        - Infinito + almacenamiento + daño
        - Estacionario + almacenamiento + daño
        - Pseudo-estacionario + almacenamiento + daño
        """
        messagebox.showinfo("Ayuda", ayuda_texto)