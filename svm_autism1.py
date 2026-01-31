import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# -----------------------------
# Step 1: Load and preprocess dataset
# -----------------------------
data = pd.read_csv("autism_dataset.csv")

encoder = LabelEncoder()
for col in data.columns:
    data[col] = encoder.fit_transform(data[col])

X = data.drop("Class_ASD", axis=1)
y = data["Class_ASD"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 2: Train SVM model
# -----------------------------
model = SVC(kernel="linear")
model.fit(X_train, y_train)

# -----------------------------
# Step 3: Take user input (QUESTIONNAIRE)
# -----------------------------
print("\nAnswer the following questions (Yes / No):\n")

def yn_input(question):
    ans = input(question + " (Yes/No): ").strip().lower()
    return 1 if ans == "yes" else 0

age = int(input("Enter age: "))
gender = input("Enter gender (M/F): ").strip().upper()
gender = 1 if gender == "M" else 0

A1 = yn_input("Does the person prefer to play alone?")
A2 = yn_input("Does the person avoid eye contact?")
A3 = yn_input("Does the person repeat words or phrases?")
A4 = yn_input("Does the person show limited facial expressions?")
A5 = yn_input("Does the person have difficulty making friends?")
A6 = yn_input("Does the person react strongly to loud sounds?")
A7 = yn_input("Does the person follow routines strictly?")
A8 = yn_input("Does the person struggle with social cues?")
A9 = yn_input("Does the person show repetitive movements?")
A10 = yn_input("Does the person have delayed speech development?")

family_history = yn_input("Is there a family history of autism?")

# -----------------------------
# Step 4: Prediction
# -----------------------------
user_data = [[
    age, gender,
    A1, A2, A3, A4, A5,
    A6, A7, A8, A9, A10,
    family_history
]]

prediction = model.predict(user_data)

print("\n--- RESULT ---")
if prediction[0] == 1:
    print("Screening Result: Autism traits detected")
else:
    print("Screening Result: Autism traits not detected")

print("\nNote: This is a screening tool, not a medical diagnosis.")
