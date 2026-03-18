import tensorflow as tf
import numpy as np
import os

# Создаем директорию для модели
os.makedirs('model', exist_ok=True)

# Загружаем MNIST датасет
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Нормализуем данные
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Преобразуем в плоский вектор
x_train = x_train.reshape(-1, 28 * 28)
x_test = x_test.reshape(-1, 28 * 28)

# Преобразуем метки в one-hot encoding
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# Создаем модель
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(784,)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Компилируем модель
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# Обучаем модель
history = model.fit(
    x_train, y_train,
    batch_size=128,
    epochs=10,
    validation_split=0.1,
    verbose=1
)

# Оцениваем на тестовом наборе
print("Oценка точности и потери")
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"   Точность: {test_accuracy * 100:.2f}%")
print(f"   Потери: {test_loss:.4f}")

model.save('model/mnist_model.keras')



