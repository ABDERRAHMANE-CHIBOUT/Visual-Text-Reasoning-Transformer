import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

def build_model(num_classes, input_shape=(32,128,1)):
    # Pretrained CNN backbone (grayscale images repeated in 3 channels)
    inp = layers.Input(shape=input_shape)
    x = layers.Concatenate()([inp, inp, inp])  # convert 1-channel → 3-channel
    base = MobileNetV2(weights='imagenet', include_top=False, input_tensor=x)
    
    # Freeze base CNN for small PC
    base.trainable = False

    # Global features
    x = layers.GlobalAveragePooling2D()(base.output)
    
    # Optional tiny transformer block
    # Simple attention-like dense block
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    # Output: meaning / category
    out = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=inp, outputs=out)
    return model