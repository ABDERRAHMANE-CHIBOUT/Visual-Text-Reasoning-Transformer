import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_data(train_dir, val_dir, img_size=(128, 32), batch_size=16):
    # simple augmentation
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=5,
        zoom_range=0.1,
        width_shift_range=0.05,
        height_shift_range=0.05
    )

    train_gen = datagen.flow_from_directory(
        train_dir,
        target_size=img_size[::-1],
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    val_gen = datagen.flow_from_directory(
        val_dir,
        target_size=img_size[::-1],
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_gen, val_gen