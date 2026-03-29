import tensorflow as tf
from src.dataset import get_data
from src.model import build_model

train_dir = 'data/train'
val_dir = 'data/val'
num_classes = 5  # e.g., warning, advertisement, info, instruction, other

train_gen, val_gen = get_data(train_dir, val_dir, img_size=(128,32), batch_size=16)
model = build_model(num_classes)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# save model
model.save('models/visual_text_reasoning_model.h5')