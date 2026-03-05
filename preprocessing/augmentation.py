
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def data_aug(train_df, val_df, test_df):
    train_aug_data = ImageDataGenerator(
    rescale = 1./255,
    rotation_range = 20,
    zoom_range = 0.1,
    width_shift_range = 0.1,
    height_shift_range = 0.1,
    horizontal_flip = True
    )
    val_aug = ImageDataGenerator(rescale=1./255)
    
    train_gen = train_aug_data.flow_from_dataframe(
        dataframe = train_df,
        x_col = "image_paths",
        y_col = "labels",
        target_size = (48, 48),
        batch_size = 32,
        class_mode ="raw"
    )
    val_gen = val_aug.flow_from_dataframe(
        dataframe = val_df,
        x_col = "image_paths",
        y_col = "labels",
        target_size = (48, 48),
        batch_size = 32,
        class_mode ="raw"
    )
    test_gen = val_aug.flow_from_dataframe(
        dataframe = test_df,
        x_col = "image_paths",
        y_col = "labels",
        target_size = (48, 48),
        batch_size = 32,
        class_mode ="raw"
    )
    return train_gen, val_gen, test_gen



