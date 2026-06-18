import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# ─────────────────────────────────────────────
# 1. LOAD DATA & PREPROCESS
# ─────────────────────────────────────────────
df = pd.read_csv("cleaned_food_spoilage_dataset.csv")

le_food = LabelEncoder()
df["Food_Type_enc"] = le_food.fit_transform(df["Food_Type"])

le_label = LabelEncoder()
df["Label_enc"] = le_label.fit_transform(df["Label"])

X = df[["Gas", "Temperature", "Time", "Food_Type_enc"]]
y = df["Label_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─────────────────────────────────────────────
# 2. MODEL COMPARISON
# ─────────────────────────────────────────────
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(probability=True)
}

results = {}

print("\n── MODEL COMPARISON ──")

for name, m in models.items():
    m.fit(X_train, y_train)
    acc = m.score(X_test, y_test) * 100
    results[name] = acc
    print(f"{name}: {acc:.2f}%")

# Plot graph
plt.figure()
plt.bar(results.keys(), results.values())
plt.title("Model Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")

for i, v in enumerate(results.values()):
    plt.text(i, v + 0.5, f"{v:.1f}%", ha='center')

plt.show()

# ─────────────────────────────────────────────
# 3. FINAL MODEL (Random Forest)
# ─────────────────────────────────────────────
model = models["Random Forest"]

print("\n✓ Final Model: Random Forest")
print(f"  Training accuracy : {model.score(X_train, y_train)*100:.1f}%")
print(f"  Test accuracy     : {model.score(X_test, y_test)*100:.1f}%")

# ─────────────────────────────────────────────
# 4. PREDICTION FUNCTION
# ─────────────────────────────────────────────
def predict_spoilage(gas_ppm, temperature, time_hrs, food_type):
    food_enc = le_food.transform([food_type])[0]

    # FIXED: Use DataFrame to avoid warning
    input_data = pd.DataFrame(
        [[gas_ppm, temperature, time_hrs, food_enc]],
        columns=["Gas", "Temperature", "Time", "Food_Type_enc"]
    )

    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]

    label = le_label.inverse_transform([prediction])[0]
    confidence = round(max(proba) * 100, 2)

    probabilities = {
        le_label.inverse_transform([i])[0]: round(p * 100, 2)
        for i, p in enumerate(proba)
    }

    return label, confidence, probabilities


# ─────────────────────────────────────────────
# 5. DISPLAY FUNCTION
# ─────────────────────────────────────────────
def display_result(gas, temp, time, food_type):
    label, confidence, probs = predict_spoilage(gas, temp, time, food_type)

    status_icons = {
        "Fresh":   "🟢",
        "Medium":  "🟡",
        "Spoiled": "🔴"
    }

    print("\n" + "=" * 45)
    print("  FOOD SPOILAGE PREDICTION RESULT")
    print("=" * 45)
    print(f"  Input Readings:")
    print(f"    Gas         : {gas} ppm")
    print(f"    Temperature : {temp} °C")
    print(f"    Time stored : {time} hrs")
    print(f"    Food type   : {food_type}")
    print("-" * 45)
    print(f"  Result  : {status_icons[label]}  {label}")
    print(f"  Confidence : {confidence}%")
    print("-" * 45)
    print("  Class Probabilities:")

    for cls, pct in sorted(probs.items(), key=lambda x: -x[1]):
        bar = "█" * int(pct / 5)
        print(f"    {cls:<10} {bar:<20} {pct:.1f}%")

    print("=" * 45)


# ─────────────────────────────────────────────
# 6. SAMPLE TESTS
# ─────────────────────────────────────────────
display_result(gas=130, temp=22.5, time=2.0, food_type="Meat")
display_result(gas=420, temp=29.0, time=10.5, food_type="Milk")
display_result(gas=850, temp=33.5, time=18.0, food_type="Fruit")


# ─────────────────────────────────────────────
# 7. INTERACTIVE MODE
# ─────────────────────────────────────────────
print("\n\n── INTERACTIVE PREDICTION ──")
print("Enter your own sensor readings (type 'quit' to exit)\n")

while True:
    try:
        gas_input = input("Gas reading (ppm)         : ")
        if gas_input.lower() == "quit":
            break

        gas   = float(gas_input)
        temp  = float(input("Temperature (°C)          : "))
        time  = float(input("Time stored (hours)       : "))
        ftype = input("Food type (Meat/Fruit/Milk): ").strip().capitalize()

        if ftype not in ["Meat", "Fruit", "Milk"]:
            print("⚠ Food type must be Meat, Fruit, or Milk")
            continue

        display_result(gas, temp, time, ftype)

    except ValueError:
        print("⚠ Please enter valid numbers")
    except KeyboardInterrupt:
        break