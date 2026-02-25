import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

auto1=pd.read_csv("D:/Winter 2023/MSc DS 2/Practicals/19-02/auto-mpg.csv")
auto1=auto1.drop('car name', axis=1)
print('\n datatypes of columns')
print(auto1.dtypes)
print('\n describe() for horsepower column')
print(auto1['horsepower'].describe())

print('\n print how many null values are there in each column')
print(auto1.isnull().sum())

auto1 = auto1.replace('?', np.nan)

# convert object datatype to float
auto1['horsepower']=auto1['horsepower'].astype(float)
print('\n datatypes after conversion of horsepower to float')
print(auto1.dtypes)
print(auto1['horsepower'].describe())

#replace ? with null values
imp_mean = SimpleImputer(missing_values=np.nan, strategy='mean')
autodf=pd.DataFrame(imp_mean.fit_transform(auto1))
autodf.columns=auto1.columns
autodf.index=auto1.index
autodf.to_csv("D:/Winter 2023/MSc DS 2/Practicals/19-02/auto-mpg1.csv")

print('\n print how many null values are there in each column')
print(autodf.isnull().sum())
print(autodf['horsepower'].describe())




