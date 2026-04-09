import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# creating the dataset
data = {
  "area" : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
  "bedrooms" : [2, 3, 1, 5, 3, 6, 3, 2 ,1, 3],
  "price" : [30, 35, 20, 50, 35, 60, 45, 50, 50, 60]
}

df = pd.DataFrame(data)

# separation of data
x = df[['area', 'bedrooms']]
y = df['price']

# creating the model

model = LinearRegression()

# split for train and test

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size= 0.2)

# training the model

model.fit(x_train, y_train)

# predicting the model

prediction = model.predict(x_test)
print("prediction:", prediction)
print("Actual value: ", y_test.values)

# mean absolute area

error = mean_absolute_error(y_test, prediction)
print("Error values: ", error)

print(model.coef_)
print(model.intercept_)