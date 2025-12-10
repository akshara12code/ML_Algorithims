#1. Importing the modules

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn.linear_model as lm #linear model is the class of the skliearn module


#2.Read the dataset
df=pd.read_csv("priceprediction.csv")
print(df.head)
print(df.describe())
new_df=df.drop("price", axis='columns')
price=df.price
#3. Instatting the LR model

lr=lm.LinearRegression()
#4. Train the model

lr.fit(new_df,price) # fit() has 2 paramenter 1 is dependant and other is independant

print(lr.coef_)
print(lr.intercept_)

print(lr.predict([[1000]]))
