import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

model = tf.keras.models.load_model("multiclass_model_without_content.keras")
label_encoder = joblib.load("label_encoder.pkl")
user_encoder = joblib.load("user_encoder.pkl")
employee_name_encoder = joblib.load("employee_name_encoder.pkl")
scaler = joblib.load("scaler.pkl")

single_input = {
    "size": 29351,
    "attachments":0,
    "off_hours": False,
    "O": 17,
    "C":42,
    "E":41,
    "A":44,
    "N":26,
    "user": "HVB0037",
    "employee_name": "Hollee Vanna Becker"
}

user_encoded = user_encoder.transform([single_input["user"]])
employee_name_encoded = employee_name_encoder.transform([single_input["employee_name"]])

input_array = np.array([[single_input["size"], single_input["attachments"], single_input["off_hours"], 
                         single_input["O"], single_input["C"], single_input["E"], single_input["A"], single_input["N"]]])
categorical_input_array = np.array([[user_encoded[0], employee_name_encoded[0]]])

input_scaled = scaler.transform(input_array)

predictions = model.predict([input_scaled, categorical_input_array])

predicted_label = label_encoder.inverse_transform(np.argmax(predictions, axis=1))

print("Predicted label:", predicted_label[0])

# 1. Prediction Probabilities Bar Chart
plt.figure(figsize=(10, 6))
sns.barplot(x=label_encoder.classes_, y=predictions[0], palette="viridis")
plt.title("Prediction Probabilities for Each Class")
plt.xlabel("Classes")
plt.ylabel("Probability")
plt.xticks(rotation=45)
plt.show()

# 2. Top-N Predictions
top_n = 3  
sorted_indices = np.argsort(predictions[0])[::-1][:top_n]
top_classes = label_encoder.inverse_transform(sorted_indices)
top_probs = predictions[0][sorted_indices]

plt.figure(figsize=(10, 6))
sns.barplot(x=top_classes, y=top_probs, palette="coolwarm")
plt.title(f"Top-{top_n} Predicted Classes")
plt.xlabel("Classes")
plt.ylabel("Probability")
plt.show()

# 3. Contribution of Features (Numeric Input)
feature_importance = input_scaled[0]
plt.figure(figsize=(10, 6))
sns.barplot(x=["size", "attachments", "off_hours", "O", "C", "E", "A", "N"], y=feature_importance, palette="plasma")
plt.title("Scaled Contribution of Numeric Features")
plt.xlabel("Numeric Features")
plt.ylabel("Scaled Value")
plt.xticks(rotation=45)
plt.show()

# 4. Heatmap of Prediction Probabilities
plt.figure(figsize=(8, 6))
sns.heatmap(predictions, annot=True, cmap="YlGnBu", xticklabels=label_encoder.classes_, yticklabels=["Input"])
plt.title("Prediction Probabilities Heatmap")
plt.xlabel("Classes")
plt.ylabel("Input")
plt.show()

# 5. Categorical Encoding Visualization
plt.figure(figsize=(10, 6))
sns.barplot(x=["user", "employee_name"], y=[user_encoded[0], employee_name_encoded[0]], palette="crest")
plt.title("Encoded Values of Categorical Features")
plt.xlabel("Categorical Features")
plt.ylabel("Encoded Value")
plt.show()

# 6. Pie Chart of Predicted Probabilities
plt.figure(figsize=(8, 8))
plt.pie(predictions[0], labels=label_encoder.classes_, autopct="%1.1f%%", startangle=140, colors=sns.color_palette("Set3", len(label_encoder.classes_)))
plt.title("Predicted Class Probabilities Distribution")
plt.show()
