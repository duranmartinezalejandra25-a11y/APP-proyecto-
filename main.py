# main.py
import tkinter as tk
from gui import App

def main():
    """Punto de entrada principal de la aplicación"""
    root = tk.Tk()
    app = App(root)
    root.mainloop()

if __name__ == "__main__":
    main()