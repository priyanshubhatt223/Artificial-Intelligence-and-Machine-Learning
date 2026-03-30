import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
# including 10 cities in dataset
d = {'area': [1000,1500,2000,2500,3000,1200,1800,2200,1400,1600],
    'bedrooms': [2,3,4,4,5,2,3,4,3,3],
    'bathrooms': [1,2,3,3,4,1,2,3,2,2],
    'city': ['Delhi','Mumbai','Bangalore','Hyderabad','Chennai','Kolkata','Pune','Ahmedabad','Jaipur','Lucknow'],
    'price': [300000,700000,650000,600000,550000,400000,620000,480000,350000,370000]}
dftr = pd.DataFrame(d)
# encoding with one-hot
dftr = pd.get_dummies(dftr, columns=['city'])
# Features and Target
X = dftr.drop('price', axis=1)
y = dftr['price']
# split using train test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Training model
mdl = LinearRegression()
mdl.fit(X_train, y_train)
# Showing options of the cities
c = ["Delhi","Mumbai","Bangalore","Hyderabad","Chennai","Kolkata","Pune","Ahmedabad","Jaipur","Lucknow"]
print("\nAvailable Cities:")
for i, c in enumerate(c, 1):
    print(f"{i}. {c}")
# taking input from the user
area = float(input("\nEnter area: "))
bedrooms = int(input("Enter bedrooms: "))
bathrooms = int(input("Enter bathrooms: "))
city_input = input("Enter city name from above list: ")
# Converting input to the model format
idt = {'area': area, 'bedrooms': bedrooms, 'bathrooms': bathrooms}
# Add all city's columns with default 0
for cc in c: 
    idt[f'city_{cc}'] = 0
# Setting selected city equals to 1
if city_input in c:
    idt[f'city_{city_input}'] = 1
else:
    print("Invalid city! Defaulting to Delhi.")
    idt['city_Delhi'] = 1
# Converting to DataFrame
idtfr = pd.DataFrame([idt])
# Ensuring same column order as training data                                                                                                      
idtfr = idtfr.reindex(columns=X.columns, fill_value=0)
# predicting the price
pp = mdl.predict(idtfr)
print("\nPredicted Price:", int(pp[0]))