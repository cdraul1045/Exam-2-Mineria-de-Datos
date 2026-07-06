#Cambios actualizados en el sistema de forma ineficaz para no alterar el funcionamiento

import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import threading

# Librerías de Machine Learning y Métricas
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, f1_score, silhouette_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA  # Para reducir dimensiones en el gráfico de clústeres

class AppAnalisisAvanzado(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema de Analítica Predictiva y Segmentación - Minería de Datos")
        
        # LÍNEA CORREGIDA: Formato correcto de dimensiones para Tkinter (Ancho x Alto)
        self.geometry("1300x850") 
        self.minsize(1100, 700)
        
        style = ttk.Style()
        style.theme_use("clam")
        
        # --- PANEL SUPERIOR DE CONTROL ---
        ctrl = ttk.Frame(self, padding=10)
        ctrl.pack(fill=tk.X)
        
        ttk.Button(ctrl, text="1. Cargar Archivo CSV", command=self.cargar_archivo).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(ctrl, text="Variable Objetivo (Clasificación):").pack(side=tk.LEFT, padx=5)
        self.combo_target = ttk.Combobox(ctrl, state="readonly", width=25)
        self.combo_target.pack(side=tk.LEFT, padx=5)
        
        self.btn_run = ttk.Button(ctrl, text="2. Ejecutar Análisis Completo", command=self.iniciar_proceso)
        self.btn_run.pack(side=tk.LEFT, padx=15)
        
        # --- CONSOLA DE REPORTES / LOG ---
        self.log = scrolledtext.ScrolledText(self, height=12, width=120, font=("Consolas", 10))
        self.log.pack(fill=tk.X, padx=10, pady=5)
        
        # --- CONTENEDOR DE PESTAÑAS PARA LOS GRÁFICOS ---
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.tab_clasif = ttk.Frame(self.notebook)
        self.tab_cluster = ttk.Frame(self.notebook)
        
        self.notebook.add(self.tab_clasif, text="Clasificación (Árboles, ROC y Confusión)")
        self.notebook.add(self.tab_cluster, text="Segmentación (Clústeres K-Means)")
        
        self.df = None
        self.archivo_ruta = ""

    def cargar_archivo(self):
        self.archivo_ruta = filedialog.askopenfilename(filetypes=[("Archivos CSV", "*.csv")])
        if not self.archivo_ruta:
            return
            
        try:
            with open(self.archivo_ruta, 'r', encoding='utf-8') as f:
                primera_linea = f.readline()
                separador = ';' if ';' in primera_linea else ','
            
            self.df = pd.read_csv(self.archivo_ruta, sep=separador)
            
            self.log.delete(1.0, tk.END)
            self.log.insert(tk.END, f"[ÉXITO] Archivo cargado correctamente: {self.archivo_ruta}\n")
            self.log.insert(tk.END, f"Dimensiones: {self.df.shape[0]} filas y {self.df.shape[1]} columnas.\n")
            self.log.insert(tk.END, f"Separador detectado automáticamente: '{separador}'\n\n")
            
            self.combo_target['values'] = list(self.df.columns)
            self.combo_target.current(len(self.df.columns) - 1)
            
        except Exception as e:
            self.log.insert(tk.END, f"[ERROR] No se pudo leer o procesar el archivo CSV: {e}\n")

    def iniciar_proceso(self):
        if self.df is None:
            self.log.insert(tk.END, "[ALERTA] Por favor, primero carga un archivo CSV válido.\n")
            return
        self.btn_run.config(state=tk.DISABLED)
        threading.Thread(target=self.procesar_todo, daemon=True).start()

    def procesar_todo(self):
        try:
            target_col = self.combo_target.get()
            df_trabajo = self.df.copy()
            
            # Preprocesamiento de variables categóricas
            le = LabelEncoder()
            for col in df_trabajo.columns:
                if df_trabajo[col].dtype == 'object':
                    df_trabajo[col] = le.fit_transform(df_trabajo[col].astype(str))
            
            df_trabajo = df_trabajo.dropna()
            
            # --- FASE 1: CLASIFICACIÓN ---
            X = df_trabajo.drop(columns=[target_col])
            y = df_trabajo[target_col]
            
            if y.nunique() > 10 and pd.api.types.is_numeric_dtype(y):
                mediana = y.median()
                y = (y >= mediana).astype(int)
                msg_target = f"Convertida a clasificación binaria usando la mediana ({mediana})"
            else:
                y = le.fit_transform(y)
                msg_target = f"Categórica original con {len(np.unique(y))} clases"

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            
            modelos = {
                "Árbol de Decisión": DecisionTreeClassifier(max_depth=4, random_state=42),
                "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
            }
            
            res_clasificacion = []
            reporte_tabla = "TABLA COMPARATIVA DE RESULTADOS DE LAS CORRIDAS:\n"
            reporte_tabla += f"{'Modelo':<22} | {'Accuracy':<10} | {'F1-Score':<10} | {'AUC':<10}\n"
            reporte_tabla += "-"*62 + "\n"
            
            es_binario = len(np.unique(y_test)) == 2
            
            for name, model in modelos.items():
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_test)[:, 1] if es_binario else preds
                else:
                    probs = preds
                
                acc = accuracy_score(y_test, preds)
                f1 = f1_score(y_test, preds, average='binary' if es_binario else 'macro')
                
                if es_binario:
                    fpr, tpr, _ = roc_curve(y_test, probs)
                    area_bajo_curva = auc(fpr, tpr)
                else:
                    fpr, tpr, area_bajo_curva = None, None, 0.0
                
                res_clasificacion.append((name, fpr, tpr, area_bajo_curva, confusion_matrix(y_test, preds)))
                reporte_tabla += f"{name:<22} | {acc*100:<9.2f}% | {f1:<10.3f} | {area_bajo_curva:<10.3f}\n"

            # --- FASE 2: SEGMENTACIÓN (K-Means) ---
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            n_clusters = 3
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X_scaled)
            
            sil_avg = silhouette_score(X_scaled, cluster_labels)
            
            # --- IMPRESIÓN DE REPORTES ---
            self.after(0, lambda: self.log.insert(tk.END, f"===========================================================\n"))
            self.after(0, lambda: self.log.insert(tk.END, f"                RESULTADOS DEL ENTRENAMIENTO               \n"))
            self.after(0, lambda: self.log.insert(tk.END, f"===========================================================\n"))
            self.after(0, lambda: self.log.insert(tk.END, f"Variable predictiva final evaluada: {target_col} ({msg_target})\n\n"))
            self.after(0, lambda: self.log.insert(tk.END, reporte_tabla + "\n"))
            self.after(0, lambda: self.log.insert(tk.END, f"MÉTRICAS DEL ALGORITMO DE SEGMENTACIÓN:\n"))
            self.after(0, lambda: self.log.insert(tk.END, f" - Algoritmo Utilizado: K-Means Clustering\n"))
            self.after(0, lambda: self.log.insert(tk.END, f" - Número de grupos (K): {n_clusters}\n"))
            self.after(0, lambda: self.log.insert(tk.END, f" - Índice Silhouette Promedio: {sil_avg:.4f}\n\n"))
            self.after(0, lambda: self.log.insert(tk.END, f"[ÉXITO] Los gráficos comparativos se han renderizado en sus respectivas pestañas.\n\n"))
            self.after(0, self.log.see, tk.END)
            
            self.after(0, self.graficar_clasificacion, res_clasificacion)
            self.after(0, self.graficar_clustering, X_scaled, cluster_labels)
            
        except Exception as e:
            self.after(0, lambda: self.log.insert(tk.END, f"[ERROR INTERNO]: {e}\n"))
        finally:
            self.after(0, lambda: self.btn_run.config(state=tk.NORMAL))

    def graficar_clasificacion(self, resultados):
        for widget in self.tab_clasif.winfo_children(): 
            widget.destroy()
        
        fig = plt.figure(figsize=(13, 4.5))
        
        # ROC
        ax_roc = fig.add_subplot(1, 3, 1)
        tiene_roc = False
        for name, fpr, tpr, area, _ in resultados:
            if fpr is not None:
                ax_roc.plot(fpr, tpr, label=f"{name} (AUC={area:.2f})")
                tiene_roc = True
        
        if tiene_roc:
            ax_roc.plot([0, 1], [0, 1], 'k--', alpha=0.5)
            ax_roc.set_title("Curva ROC Comparativa")
            ax_roc.set_xlabel("Falsos Positivos")
            ax_roc.set_ylabel("Verdaderos Positivos")
            ax_roc.legend(loc="lower right")
            ax_roc.grid(True, alpha=0.3)
        else:
            ax_roc.text(0.1, 0.5, "ROC disponible solo para\nClasificación Binaria", fontsize=10, weight='bold')
            ax_roc.set_title("Curva ROC")
        
        # Matrices de Confusión
        for idx, (name, _, _, _, cm) in enumerate(resultados):
            ax_cm = fig.add_subplot(1, 3, idx + 2)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm, cbar=False)
            ax_cm.set_title(f"Matriz: {name}")
            ax_cm.set_xlabel("Predicho")
            ax_cm.set_ylabel("Real")
            
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.tab_clasif)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def graficar_clustering(self, X_scaled, labels):
        for widget in self.tab_cluster.winfo_children(): 
            widget.destroy()
        
        fig = plt.figure(figsize=(11, 4.5))
        ax = fig.add_subplot(1, 1, 1)
        
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='plasma', alpha=0.6, edgecolors='none')
        ax.set_title("Segmentación mediante K-Means (Visualización PCA)")
        ax.set_xlabel("Componente Principal 1")
        ax.set_ylabel("Componente Principal 2")
        
        legend = ax.legend(*scatter.legend_elements(), title="Grupos")
        ax.add_artist(legend)
        ax.grid(True, alpha=0.2)
        
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.tab_cluster)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

if __name__ == "__main__":
    app = AppAnalisisAvanzado()
    app.mainloop()