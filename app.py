from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

app = Flask(__name__)

# =============================
# 1. LOAD & PREPROCESS DATA
# =============================
data = pd.read_csv("autism_dataset.csv")

# Encode categorical features properly
data["Gender"] = data["Gender"].map({"M": 1, "F": 0})
data["Family_History"] = data["Family_History"].map({"Yes": 1, "No": 0})

for col in ["A1","A2","A3","A4","A5","A6","A7","A8","A9","A10"]:
    data[col] = data[col].map({"Yes": 1, "No": 0})

# Split features & target
X = data.drop("Class_ASD", axis=1)
y = data["Class_ASD"].map({"Yes": 1, "No": 0})

# Train-test split
X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# 2. SCALE FEATURES
# =============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# =============================
# 3. TRAIN BALANCED SVM
# =============================
model = SVC(kernel="linear", class_weight="balanced")
model.fit(X_train_scaled, y_train)

# =============================
# 4. ROUTES
# =============================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    age = int(request.form["age"])
    gender = 1 if request.form["gender"] == "Male" else 0

    answers = [
        1 if request.form[f"A{i}"] == "Yes" else 0
        for i in range(1, 11)
    ]

    family_history = 1 if request.form["family"] == "Yes" else 0

    # Create input vector (SAME ORDER AS TRAINING)
    user_data = [[
        age, gender,
        *answers,
        family_history
    ]]

    # Scale user input
    user_data_scaled = scaler.transform(user_data)

    prediction = model.predict(user_data_scaled)[0]

    result = (
        "Autism traits detected"
        if prediction == 1
        else "No autism traits detected"
    )

    return render_template("result.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
