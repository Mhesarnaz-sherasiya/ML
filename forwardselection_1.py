import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

#load dataset
df= pd.read_csv("auto-mpg.csv")


# replace '?' with NaN
df.replace('?',np.nan,inplace=True)

#convert horsepowere to numeric
df['horsepower']=pd.to_numeric(df['horsepower'])

#drop missing values
df=df.dropna()

#drop non-numeric column (car name)

if 'car name' in df.columns:
    df = df.drop(columns=['car name'])



#define features and target
x = df.drop(columns=['mpg'])
y = df['mpg']

# train- test split
x_train, x_test, y_train, y_test = train_test_split(
    x,y,test_size=0.2, random_state=42)

#remaining_features → features not yet selected
#selected_features → features already selected
#best_score → best R² score achieved so far
#We initialize best_score = -∞ so that the first feature always improves the score.


remaining_features = list(x.columns)
selected_features = []
best_score = -np.inf

print("forward feature selection process:\n")



#The loop continues until:
#No features remain, OR
#Adding a new feature does not improve performance

while remaining_features:
    scores = []

  #We temporarily add one feature at a time to the selected set.
    for feature in remaining_features:
        features_to_test = selected_features + [feature]

        #trian regression model using only the selected + candidate feature.
        #this is the wrapper machanism (model-based evaluation).

        model = LinearRegression()
        model.fit(x_train[features_to_test],y_train)

        y_pred = model.predict(x_test[features_to_test])
        score = r2_score(y_test, y_pred)

        scores.append((score, feature))

       #Sort features by R² score.
       #Select feature giving highest improvement.

        scores.sort(reverse = True)
        current_best_score,best_feature = scores[0]


#If adding the feature improves R²:
#Update best_score
#Add feature permanently
#Remove from remaining list
#Else:
#Stop algorithm (no further improvement)

        if current_best_score > best_score:
            best_score = current_best_score
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)

            print(f"added: {best_feature}, R2 score: {best_score:.4f}")
        else:
                break
    print("\nfinal selected feature:")
    print(selected_features)
