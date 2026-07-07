import joblib
import matplotlib.pyplot as plt
import os

os.system("cls")

print("="*60)
print(" HOUSE PRICE PREDICTION SYSTEM")
print(" Machine learning Project")
print("="*60)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# Load Dataset
data = pd.read_csv("house_price.csv")

print("House Price Dataset\n")
print(data)

# Features and Target
# Features

X = data[[
    "Area",
    "Bedrooms",
    "Bathrooms",
    "Parking",
    "LocationScore",
    "RailwayKM",
    "BusStandKM",
    "SchoolKM",
    "HospitalKM",
    "HouseAge"
]]

# Target
y = data["Price"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)
joblib.dump(model, "house_price_model.pkl")
print("Model saved successfully as house_price_model.pkl")

print("\nModel Trained Successfully!")

# Accuracy
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# User Input
print("\n========= HOUSE DETAILS =========")

area=float(input("Area (sqft): "))
bed=int(input("Bedrooms: "))
bath=int(input("Bathrooms: "))
parking=int(input("Parking (0/1/2): "))
location=float(input("Location Score (1-10): "))
rail=float(input("Railway Distance KM: "))
bus=float(input("Bus Stand Distance KM: "))
school=float(input("School Distance KM: "))
hospital=float(input("Hospital Distance KM: "))
age=float(input("House Age: "))

new_house=pd.DataFrame({
"Area":[area],
"Bedrooms":[bed],
"Bathrooms":[bath],
"Parking":[parking],
"LocationScore":[location],
"RailwayKM":[rail],
"BusStandKM":[bus],
"SchoolKM":[school],
"HospitalKM":[hospital],
"HouseAge":[age]
})

print("\nPredicting House Price...")
print("_"*60)
prediction=model.predict(new_house)
price=prediction[0]

from sklearn.metrics import r2_score 

accuracy=r2_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy*100:.2f}%")

print("\n" + "="*60)
print("              PREDICTION RESULT")
print("="*60)

print(f"Estimated House Price : ₹{price:,.0f}")

if price < 3000000:
    category = "Budget House"
elif price < 6000000:
    category = "Standard House"
elif price < 10000000:
    category = "Premium House"
else:
    category = "Luxury House"

print(f"Category              : {category}")
print("Model Used            : Linear Regression")
print("Status                : Prediction Successful")
plt.figure(figsize=(6,4))

plt.bar(
    ["Predicted Price"],
    [price],
)

plt.title("House Price Prediction")
plt.ylabel("Price (₹)")

plt.text(
    0,
    price,
    f"₹{price:,.0f}",
    ha="center"
)

plt.show()
print("="*60)

# Graph
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Price")
plt.show()

choice = input("\nDo you want to predict another house? (y/n): ")

if choice.lower() == "y":
    print("Run the program again.")
else:
    print("\nThank you for using House Price Prediction System.")