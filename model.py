import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# 1. Load the correct dataset
df = pd.read_csv("StudentsPerformance.csv")

# 2. Prepare the data with TWO features
# This is the crucial part that must match the web form
features = df[['reading score', 'writing score']]
target = df['math score']

# 3. Split the data
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

# 4. Create and train the model
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# 5. Save the trained model to a file
# This will create the new, correct model.pkl file
with open('model.pkl', 'wb') as file:
    pickle.dump(regressor, file)

print("Model trained and saved as model.pkl")

