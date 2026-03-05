from preprocessing.load_data import get_data, create_df
from preprocessing.augmentation import data_aug
from cancernet.model import CancerNet
from keras.optimizers import Adagrad
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np


INIT_LR=1e-2
NUM_EPOCHS=40
BS=32

img_paths, labels, patient_ids = get_data('/Volumes/Sachin/Computer science/Machine Learning/ML-Projects/Breast-cancer/data')
train_df, test_df, val_df = create_df(img_paths, labels, patient_ids)
train_gen, val_gen, test_gen = data_aug(train_df, val_df, test_df)

model=CancerNet.build(width=48,height=48,depth=3,classes=2)
opt=Adagrad(learning_rate=INIT_LR,decay=INIT_LR/NUM_EPOCHS)
model.compile(loss="binary_crossentropy",optimizer=opt,metrics=["accuracy"])

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_df["labels"]),
    y=train_df["labels"]
)

class_weights = dict(enumerate(class_weights))


history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5,
    class_weight=class_weights
)

test_loss, test_acc = model.evaluate(test_gen)

print("Test Accuracy:", test_acc)

pred = model.predict(test_gen)
pred = (pred > 0.5).astype(int)


print(classification_report(test_df["labels"], pred))



plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title("Model Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"])
plt.show()

