import tensorflow as tf
from src.model import build_model
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model('models/visual_text_reasoning_model.h5')

# Example inference
def predict(img_path, class_names):
    img = image.load_img(img_path, target_size=(32,128), color_mode='grayscale')
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    pred = model.predict(img_array)
    idx = np.argmax(pred)
    return class_names[idx]

class_names = ['warning', 'advertisement', 'info', 'instruction', 'other']
print(predict('data/val/warning/img1.png', class_names))