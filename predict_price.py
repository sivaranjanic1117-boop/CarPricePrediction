import joblib
import pandas as pd

model = joblib.load("car_price_model.pkl")

print("=== Car Price Prediction ===")

present_price = float(input("Enter current ex-showroom price (in lakhs): "))
driven_kms = int(input("Enter distance driven (in kms): "))
owner = int(input("Enter number of previous owners (0,1,2,...): "))
car_age = int(input("Enter car age (in years): "))

fuel_type = input("Fuel Type (Petrol/Diesel/CNG): ").lower()
fuel_diesel = 1 if fuel_type == 'diesel' else 0
fuel_petrol = 1 if fuel_type == 'petrol' else 0

selling_type = input("Selling Type (Dealer/Individual): ").lower()
selling_individual = 1 if selling_type == 'individual' else 0

transmission = input("Transmission (Manual/Automatic): ").lower()
trans_manual = 1 if transmission == 'manual' else 0

new_car = pd.DataFrame({
    'Present_Price': [present_price],
    'Driven_kms': [driven_kms],
    'Owner': [owner],
    'Car_Age': [car_age],
    'Fuel_Type_Diesel': [fuel_diesel],
    'Fuel_Type_Petrol': [fuel_petrol],
    'Selling_type_Individual': [selling_individual],
    'Transmission_Manual': [trans_manual]
})

predicted_price = model.predict(new_car)
print(f"\nPredicted Selling Price: {predicted_price[0]:.2f} lakhs")
