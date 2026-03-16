import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import os
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import random

images = np.load("images.npy")
labels = np.load("labels.npy")
print(images.shape)
print(labels.shape)
resized = []
for img in images:
    resized.append(cv2.resize(img,(224,224)))
images = np.array(resized)
images = images / 255.0

X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

model = Sequential()
model.add(Conv2D(32,(3,3),activation='relu',input_shape=(224,224,3)))
model.add(MaxPooling2D(2,2))
model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D(2,2))
model.add(Conv2D(128,(3,3),activation='relu'))
model.add(MaxPooling2D(2,2))
model.add(Flatten())
model.add(Dense(128,activation='relu'))
model.add(Dense(1))
model.compile(optimizer='adam',loss='mse')
model.summary()

#Fixed model issue, save as .keras instead of h5 incase
if os.path.exists("crowd_model.h5"):
    print("Loading saved model...")
    model = load_model("crowd_model.h5", compile=False)
    model.compile(optimizer="adam", loss="mse")
else:
    print("Training model...")
    history = model.fit(X_train,y_train,epochs=15,batch_size=16,validation_split=0.1)
    model.save("crowd_model.h5")
pred = model.predict(X_test)

# Try with random dataset
index = random.randint(0, len(X_test)-1)
test_image = X_test[index]
predicted_count = pred[index][0]
actual_count = y_test[index][0]
image_display = (test_image * 255).astype("uint8")
cv2.putText(image_display,f"Predicted: {predicted_count:.1f}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
cv2.putText(image_display,f"Actual: {actual_count}",(20,80),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)
plt.imshow(image_display)
plt.title("Crowd Counting Prediction")
plt.axis("off")
plt.show()

# Eval Metrics
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
print("MAE:", mae)
print("RMSE:", rmse)

plt.plot(y_test[:50], label="Actual Count")
plt.plot(pred[:50], label="Predicted Count")
plt.legend()
plt.title("Crowd Count Prediction")
plt.show()