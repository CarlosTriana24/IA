import numpy as np
from keras import layers, models
import matplotlib.pyplot as plt

# --- 1. Preparar datos ---
def int_to_bits(n, bits=8):
    """Convierte un entero a un vector binario de tamaño fijo."""
    back = np.array([(n >> i) & 1 for i in range(bits)], dtype=np.float32)
    return back

BITS = 8
X = np.array([int_to_bits(i, BITS) for i in range(256)])
y = np.array([i % 2 for i in range(256)], dtype=np.float32)

# Dividir en entrenamiento (80%) y prueba (20%)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# --- 2. Crear el modelo ---
model = models.Sequential([
    layers.Input(shape=(BITS,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # salida binaria (0 o 1)
])
# capa = tf.keras.layers.Dense(units=1, input_shape=[BITS])
# model = tf.keras.Sequential([capa])

# --- 3. Compilar ---
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- 4. Entrenar ---
history = model.fit(X_train, y_train, epochs=100, batch_size=16, verbose=1)

# --- 5. Evaluar ---
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nPrecisión en test: {acc*100:.2f}%")
1
# --- 6. Probar con ejemplos ---
print("\nPerdidas y aciertos en test:")
plt.xlabel('# Epoca')
plt.ylabel('Magnitud de pérdidad')
plt.plot(history.history['loss'], label='Perdida')
plt.plot(history.history['accuracy'], label='Precisión')
plt.legend()
plt.show()

print("\nPrueba manual:")
while True:
    try:
        n = input("Ingrese un numero o presione q para salir: ")
        if(n.lower() == 'q'):
            break
        n = int(n)
        bits = int_to_bits(n, BITS).reshape(1, -1)
        prob = model.predict(bits, verbose=0)[0][0]
        pred = 1 if prob >= 0.5 else 0
        print(f"Número {n:3d} -> predicción: {'IMPAR' if pred else 'PAR'} (prob={prob:.4f})")
    except ValueError:
        print("Error: ingrese un número entero.")
