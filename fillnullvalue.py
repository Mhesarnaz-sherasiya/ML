import pandas as pd
import numpy as np

auto1=pd.read_csv("D:\7014\ML\auto-mpg.csv")
auto1=auto1.drop('car name', axis=1)
print('\n datatypes of columns')
print(auto1.dtypes)
print('\n describe() for horsepower column')
print(auto1['horsepower'].describe())

print('\n print how many null values are there in each column')
print(auto1.isnull().sum())

#replace ? with null values
auto1 = auto1.replace('?', np.nan)

print('\n print how many null values are there in each column')
print(auto1.isnull().sum())

# convert object datatype to float
auto1['horsepower']=auto1['horsepower'].astype(float)
print('\n datatypes after conversion of horsepower to float')
print(auto1.dtypes)
print(auto1['horsepower'].describe())

print('\n print mean of each column')
print(auto1.mean())

print('\n after fill null value with mean of the column')
auto2=auto1.fillna(auto1.mean())
auto2.to_csv("D:\7014\ML\auto-mpg2.csv")
print(auto2['horsepower'].describe())


print('\n print median of each column')
print(auto1.median())


print('\n after fill null value with median of the column')
auto3=auto1.fillna(auto1.median())
auto3.to_csv("D:\7014\ML\auto-mpg3.csv")
print(auto3['horsepower'].describe())
