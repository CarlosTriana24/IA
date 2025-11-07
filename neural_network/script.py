import numpy as np
import matplotlib.pyplot as plt

#Paso 1: Importaciones y Configuración
# Semilla para reproducibilidad
np.random.seed(42)


# Paso 2: Generar y Preparar Datos
def generar_datos(n_muestras=1000):
    """Generar datos de entrenamiento y prueba"""
    # Generar números aleatorios
    numeros = np.random.randint(0, 100, n_muestras)
    
    # Convertir a representación binaria (8 bits)
    X = np.array([list(map(int, format(num, '08b'))) for num in numeros])
    
    # Etiquetas: 0 para par, 1 para impar
    y = (numeros % 2).reshape(-1, 1)
    
    return X.astype(float), y.astype(float)

# Generar datos
X, y = generar_datos(2000)

# Dividir en entrenamiento y prueba
def dividir_datos(X, y, porcentaje_entrenamiento=0.8):
    n_entrenamiento = int(len(X) * porcentaje_entrenamiento)
    indices = np.random.permutation(len(X))
    
    X_entrenamiento = X[indices[:n_entrenamiento]]
    y_entrenamiento = y[indices[:n_entrenamiento]]
    X_prueba = X[indices[n_entrenamiento:]]
    y_prueba = y[indices[n_entrenamiento:]]
    
    return X_entrenamiento, X_prueba, y_entrenamiento, y_prueba

X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = dividir_datos(X, y)




# Paso 3: Implementar Funciones de Activación y Pérdida
def sigmoid(x):
    """Función sigmoid para salida binaria"""
    return 1 / (1 + np.exp(-np.clip(x, -250, 250)))  # Clip para estabilidad

def sigmoid_derivative(x):
    """Derivada de sigmoid"""
    return x * (1 - x)

def relu(x):
    """Función ReLU"""
    return np.maximum(0, x)

def relu_derivative(x):
    """Derivada de ReLU"""
    return (x > 0).astype(float)

def perdida_entropia_cruzada_binaria(y_real, y_pred):
    """Pérdida de entropía cruzada para clasificación binaria"""
    epsilon = 1e-8  # Para evitar log(0)
    return -np.mean(y_real * np.log(y_pred + epsilon) + 
                   (1 - y_real) * np.log(1 - y_pred + epsilon))



# Paso 4: Implementar la Red Neuronal
class RedNeuronalParImpar:
    def __init__(self, capas=[8, 16, 8, 1]):
        """
        capas: [entrada, oculta1, oculta2, ..., salida]
        Por defecto: 8 entradas (bits), 16 neuronas ocultas, 8 ocultas, 1 salida
        """
        self.capas = capas
        self.pesos = []
        self.sesgos = []
        
        # Inicializar pesos y sesgos
        for i in range(len(capas) - 1):
            # Inicialización He para ReLU
            std = np.sqrt(2.0 / capas[i])
            peso = np.random.randn(capas[i], capas[i+1]) * std
            sesgo = np.zeros((1, capas[i+1]))
            
            self.pesos.append(peso)
            self.sesgos.append(sesgo)
    
    def forward(self, X):
        """Propagación hacia adelante"""
        self.activaciones = [X]  # Capa de entrada
        self.zs = []  # Valores antes de activación
        
        # Capas ocultas
        for i in range(len(self.pesos) - 1):
            z = np.dot(self.activaciones[-1], self.pesos[i]) + self.sesgos[i]
            self.zs.append(z)
            activacion = relu(z)
            self.activaciones.append(activacion)
        
        # Capa de salida (sigmoid para clasificación binaria)
        z_final = np.dot(self.activaciones[-1], self.pesos[-1]) + self.sesgos[-1]
        self.zs.append(z_final)
        activacion_final = sigmoid(z_final)
        self.activaciones.append(activacion_final)
        
        return activacion_final
    
    def backward(self, X, y, tasa_aprendizaje=0.01):
        """Backpropagation"""
        m = X.shape[0]
        
        # Calcular gradiente de la capa de salida
        delta = (self.activaciones[-1] - y) / m
        gradientes_pesos = [np.dot(self.activaciones[-2].T, delta)]
        gradientes_sesgos = [np.sum(delta, axis=0, keepdims=True)]
        
        # Propagación hacia atrás a través de capas ocultas
        for i in range(len(self.pesos)-2, -1, -1):
            delta = np.dot(delta, self.pesos[i+1].T) * relu_derivative(self.activaciones[i+1])
            grad_peso = np.dot(self.activaciones[i].T, delta)
            grad_sesgo = np.sum(delta, axis=0, keepdims=True)
            
            gradientes_pesos.append(grad_peso)
            gradientes_sesgos.append(grad_sesgo)
        
        # Revertir gradientes
        gradientes_pesos.reverse()
        gradientes_sesgos.reverse()
        
        # Actualizar pesos y sesgos
        for i in range(len(self.pesos)):
            self.pesos[i] -= tasa_aprendizaje * gradientes_pesos[i]
            self.sesgos[i] -= tasa_aprendizaje * gradientes_sesgos[i]
    
    def entrenar(self, X, y, epocas=1000, tasa_aprendizaje=0.01, verbose=True):
        """Entrenar la red neuronal"""
        perdidas = []
        precisiones = []
        
        for epoca in range(epocas):
            # Forward pass
            salida = self.forward(X)
            
            # Calcular pérdida y precisión
            perdida = perdida_entropia_cruzada_binaria(y, salida)
            precision = self.calcular_precision(X, y)
            
            perdidas.append(perdida)
            precisiones.append(precision)
            
            # Backward pass
            self.backward(X, y, tasa_aprendizaje)
            
            if verbose and epoca % 100 == 0:
                print(f"Época {epoca}: Pérdida = {perdida:.4f}, Precisión = {precision:.2f}%")
        
        return perdidas, precisiones
    
    def predecir(self, X):
        """Hacer predicciones"""
        return (self.forward(X) > 0.5).astype(int)
    
    def calcular_precision(self, X, y):
        """Calcular precisión"""
        predicciones = self.predecir(X)
        return np.mean(predicciones == y) * 100
    
    def probar_numeros_especificos(self):
        """Probar la red con números específicos"""
        numeros_prueba = [0, 1, 2, 25, 50, 75, 99]
        
        print("\n--- Probando números específicos ---")
        for num in numeros_prueba:
            # Convertir a representación binaria
            binario = np.array([list(map(int, format(num, '08b')))])
            prediccion = self.forward(binario)[0, 0]
            clase = "PAR" if prediccion < 0.5 else "IMPAR"
            confianza = prediccion if prediccion > 0.5 else 1 - prediccion
            
            print(f"Número {num:2d} → {clase:6s} (confianza: {confianza:.3f})")



# Paso 5: Entrenar y Evaluar el Modelo
# Crear y entrenar la red
print("Creando red neuronal para clasificación PAR/IMPAR...")
red = RedNeuronalParImpar(capas=[8, 32, 16, 1])  # 8 entradas, 32 ocultas, 16 ocultas, 1 salida

print("Iniciando entrenamiento...")
perdidas, precisiones = red.entrenar(
    X_entrenamiento, y_entrenamiento, 
    epocas=800, 
    tasa_aprendizaje=0.1,
    verbose=True
)

# Evaluar en datos de prueba
precision_prueba = red.calcular_precision(X_prueba, y_prueba)
print(f"\n--- RESULTADOS FINALES ---")
print(f"Precisión en entrenamiento: {precisiones[-1]:.2f}%")
print(f"Precisión en prueba: {precision_prueba:.2f}%")

# Probar con números específicos
red.probar_numeros_especificos()



# Paso 6: Visualizar Resultados
def visualizar_resultados(perdidas, precisiones):
    """Visualizar el progreso del entrenamiento"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Gráfico de pérdida
    ax1.plot(perdidas)
    ax1.set_title('Pérdida durante el Entrenamiento')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Pérdida')
    ax1.grid(True)
    
    # Gráfico de precisión
    ax2.plot(precisiones)
    ax2.set_title('Precisión durante el Entrenamiento')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Precisión (%)')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

# Mostrar gráficos
visualizar_resultados(perdidas, precisiones)

# Probar la red manualmente
def probar_manualmente(red):
    """Función para probar números manualmente"""
    print("\n--- Prueba Manual ---")
    while True:
        try:
            entrada = input("Ingresa un número (0-99) o 'q' para salir: ")
            if entrada.lower() == 'q':
                break
            
            numero = int(entrada)
            binario = np.array([list(map(int, format(numero, '16b')))])
            prediccion = red.forward(binario)[0, 0]
            clase = "PAR" if prediccion < 0.5 else "IMPAR"
            confianza = prediccion if prediccion > 0.5 else 1 - prediccion
            print(f"  {numero} es {clase} (confianza: {confianza*100:.1f}%)")
        except ValueError:
            print("  Entrada inválida")

probar_manualmente(red)