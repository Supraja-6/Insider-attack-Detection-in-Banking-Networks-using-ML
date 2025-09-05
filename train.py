import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay, precision_recall_curve
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance

data = pd.read_csv("dataset.csv")

numeric_features = ["size", "attachments", "off_hours", "O", "C", "E", "A", "N"]
categorical_features = ["user", "employee_name"]  # Removed "content" column
target_column = "target"

X_numeric = data[numeric_features]
X_categorical = data[categorical_features]
y = data[target_column]

X_numeric = X_numeric.fillna(0)  # Replace NaN with 0 for numeric data
X_categorical = X_categorical.fillna("Unknown")  # Replace NaN with "Unknown" for categorical data

user_encoder = LabelEncoder()
employee_name_encoder = LabelEncoder()

X_categorical["user"] = user_encoder.fit_transform(X_categorical["user"])
X_categorical["employee_name"] = employee_name_encoder.fit_transform(X_categorical["employee_name"])

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

joblib.dump(user_encoder, "user_encoder2.pkl")
joblib.dump(employee_name_encoder, "employee_name_encoder2.pkl")
joblib.dump(label_encoder, "label_encoder2.pkl")

X_numeric_train, X_numeric_test, X_categorical_train, X_categorical_test, y_train, y_test = train_test_split(
    X_numeric, X_categorical, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_numeric_train = scaler.fit_transform(X_numeric_train)
X_numeric_test = scaler.transform(X_numeric_test)

joblib.dump(scaler, "scaler2.pkl")

numeric_input = layers.Input(shape=(len(numeric_features),), name="numeric_input")
categorical_input = layers.Input(shape=(len(categorical_features),), name="categorical_input")

numeric_branch = layers.Dense(32, activation="relu")(numeric_input)
numeric_branch = layers.Dense(16, activation="relu")(numeric_branch)

categorical_branch = layers.Dense(16, activation="relu")(categorical_input)

combined = layers.Concatenate()([numeric_branch, categorical_branch])
combined = layers.Dense(64, activation="relu")(combined)
combined = layers.Dropout(0.3)(combined)
combined = layers.Dense(32, activation="relu")(combined)

output = layers.Dense(len(label_encoder.classes_), activation="softmax", name="output")(combined)

model = models.Model(inputs=[numeric_input, categorical_input], outputs=output)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    {"numeric_input": X_numeric_train, "categorical_input": X_categorical_train},
    y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=32,
    verbose=1
)

evaluation = model.evaluate(
    {"numeric_input": X_numeric_test, "categorical_input": X_categorical_test},
    y_test,
    verbose=1
)

print("Test Loss:", evaluation[0])
print("Test Accuracy:", evaluation[1])

model.save("multiclass_model_without_content2.keras")
print("Model and preprocessing files saved successfully!")

plt.figure(figsize=(10, 6))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Loss over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Accuracy over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

y_pred = np.argmax(model.predict({"numeric_input": X_numeric_test, "categorical_input": X_categorical_test}), axis=1)

conf_matrix = confusion_matrix(y_test, y_pred, labels=np.arange(len(label_encoder.classes_)))
plt.figure(figsize=(10, 7))
ConfusionMatrixDisplay(conf_matrix, display_labels=label_encoder.classes_).plot(cmap="Blues", ax=plt.gca())
plt.title("Confusion Matrix")
plt.show()

plt.figure(figsize=(10, 6))
sns.countplot(x=y_pred)
plt.title("Distribution of Predictions")
plt.xlabel("Predicted Classes")
plt.ylabel("Count")
plt.xticks(ticks=np.arange(len(label_encoder.classes_)), labels=label_encoder.classes_, rotation=45)
plt.show()

report = classification_report(y_test, y_pred, target_names=label_encoder.classes_, output_dict=True)
class_wise_accuracy = [report[cls]["recall"] for cls in label_encoder.classes_]
plt.figure(figsize=(10, 6))
sns.barplot(x=label_encoder.classes_, y=class_wise_accuracy, palette="viridis")
plt.title("Class-wise Accuracy")
plt.xlabel("Classes")
plt.ylabel("Accuracy")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(12, 8))
for i, cls in enumerate(label_encoder.classes_):
    precision, recall, _ = precision_recall_curve((y_test == i).astype(int), model.predict({"numeric_input": X_numeric_test, "categorical_input": X_categorical_test})[:, i])
    plt.plot(recall, precision, label=f"Class: {cls}")
plt.title("Precision-Recall Curves")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid()
plt.show()
