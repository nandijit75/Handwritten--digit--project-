"""
Version B: MNIST digit recognition using a Convolutional Neural Network (CNN).
This uses a different image-processing model from Version A.
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load handwritten digit images.
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Normalize images and add a channel dimension for the CNN.
x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]
x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]

# 3. Create convolution and pooling layers to learn image patterns.
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax")
])

# 4. Compile the CNN.
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 5. Train and validate the network.
history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

# 6. Evaluate using test images the model has not trained on.
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"CNN test accuracy: {test_accuracy * 100:.2f}%")

# 7. Display a prediction for one test image.
index = 10
scores = model.predict(x_test[index:index + 1], verbose=0)
predicted_digit = int(np.argmax(scores))

plt.imshow(x_test[index].squeeze(), cmap="gray")
plt.title(f"Actual: {y_test[index]} | CNN prediction: {predicted_digit}")
plt.axis("off")
plt.show()

# 8. Save the trained CNN.
model.save("mnist_cnn_model.keras")
