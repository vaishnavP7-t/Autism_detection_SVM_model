import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# -----------------------------
# Train model using dataset
# -----------------------------
data = pd.read_csv("autism_dataset.csv")

encoder = LabelEncoder()
for col in data.columns:
    data[col] = encoder.fit_transform(data[col])

X = data.drop("Class_ASD", axis=1)
y = data["Class_ASD"]

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = SVC(kernel="linear")
model.fit(X_train, y_train)

# -----------------------------
# Read Google Form responses
# -----------------------------
responses = pd.read_csv("form_responses.csv")

# Clean column names (remove extra spaces)
responses.columns = responses.columns.str.strip()

# Rename columns to match training data
responses = responses.rename(columns={
    "Q1. Age": "Age",
    "Q2. Gender": "Gender",
    "Q3.  Does the person prefer to play alone?": "A1",
    "Q4.  Does the person avoid eye contact?": "A2",
    "Q5. Does the person repeat words or phrases?": "A3",
    "Q6. Does the person show limited facial expressions?": "A4",
    "Q7. Does the person have difficulty making friends?": "A5",
    "Q8.  Does the person react strongly to loud sounds?": "A6",
    "Q9. Does the person follow routines strictly?": "A7",
    "Q10.  Does the person struggle with social cues?": "A8",
    "Q11.  Does the person show repetitive movements?": "A9",
    "Q12. Does the person have delayed speech development?": "A10",
    "Q13. Family history of autism?": "Family_History"
})

# Encode Gender
responses["Gender"] = responses["Gender"].map({"Male": 1, "Female": 0})

# Encode Yes/No answers
for col in ["A1","A2","A3","A4","A5","A6","A7","A8","A9","A10","Family_History"]:
    responses[col] = responses[col].map({"Yes": 1, "No": 0})

# -----------------------------
# Predict for each response
# -----------------------------
predictions = model.predict(responses)

responses["Prediction"] = predictions.map({
    1: "Autism traits detected",
    0: "No autism traits detected"
})

print("\n--- Screening Results ---")
print(responses[["Prediction"]])
