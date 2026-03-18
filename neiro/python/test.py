import tensorflow as tf
import numpy as np
from PIL import Image
import sys
import os
import cv2

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

model = tf.keras.models.load_model('model/mnist_model.keras')

def predict_digit(image_path):
    # Загружаем изображение
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        img = Image.open(image_path).convert('L')
        img = np.array(img)
    
    # Изменяем размер
    img = cv2.resize(img, (28, 28))
    
    # Нормализуем
    img_array = img.astype('float32') / 255.0
    img_vector = img_array.reshape(1, 784)
    prediction = model.predict(img_vector, verbose=0)
    predicted_digit = np.argmax(prediction[0])
    confidence = prediction[0][predicted_digit]
    return predicted_digit, confidence, prediction[0]

if len(sys.argv) > 1:
    image_path = sys.argv[1]
    try:
        predicted_digit, confidence, all_probs = predict_digit(image_path)
        print(f"Цифра: {predicted_digit}")
        print(f"Уверенность: {confidence:.2%}")
    except Exception as e:
        print(f"Ошибка: {e}")
else:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test.astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28 * 28)
    predictions = model.predict(x_test, verbose=0)
    predicted_digits = np.argmax(predictions, axis=1)
    correct_total = np.sum(predicted_digits == y_test)
    accuracy = correct_total / len(y_test) * 100
    print(f"Точность: {accuracy:.2f}%")
