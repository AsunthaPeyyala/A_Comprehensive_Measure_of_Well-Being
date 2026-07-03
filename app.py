from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

app = Flask(__name__)

model = pickle.load(open("HDI.pkl", "rb"))


@app.route("/")
def home():
    return render_template("home.html")

@app.route("/Prediction", methods=["GET", "POST"])
def prediction():
    return render_template("indexnew.html")

@app.route("/Home", methods=["GET", "POST"])
def my_home():
    return render_template("home.html")

Development = pd.read_csv("HDI.csv")
print(Development.head())
print(Development.shape)

print(list(Development.columns))
print(list(Development.columns))
print("Column 4 name:", Development.columns[4])
print(Development.columns[:10])
for c in Development.columns:
    if "Life Expectancy" in c:
        print(c)

data1 = Development.head(20)

print(Development["Country"].unique())

import seaborn as sns
import matplotlib.pyplot as plt

#sns.stripplot(x="Mean years of schooling", y="HDI", data=data1, jitter=True)
#plt.xticks(rotation=90)
#plt.show()
#sns.stripplot(x="Life expectancy", y="HDI", data=data1, jitter=True)
sns.stripplot(
    x="Life Expectancy at Birth (2021)",
    y="Human Development Index (2021)",
    data=data1,
    jitter=True
)

#sns.stripplot(x="Life expectancy", y="HDI", data=data1, jitter=True)
#plt.xticks(rotation=90)
#plt.show()
heat = Development.select_dtypes(include='number')
sns.heatmap(heat.corr())

plt.savefig("heatmap.png")
plt.close()

# ===== Epic 4 starts here =====

# Independent Variables
X = Development.iloc[:, [2,5,6,7,67]]
print(X.columns)
print(X.columns.tolist())
print(X.head())
X = pd.DataFrame(X)


from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

from sklearn.preprocessing import LabelEncoder

for col in X.columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

print(X.head())
print(X["Human Development Groups"].head())
print(X.dtypes)

# Dependent Variable
y = Development.iloc[:,4].values
y = pd.DataFrame(y)
from sklearn.preprocessing import LabelEncoder

le_y = LabelEncoder()

y[0] = le_y.fit_transform(y[0].astype(str))
print(y.head())
print(y.dtypes)

#===== End of Epic 4 Story 1 =====

# Finding null values
X.isnull().sum()

# Replacing null values with the mean
X = X.fillna(0)

# Check again
print(X.isnull().sum())

# ===== End of Epic 4 Story 2 : Checking and handling null valuesS =====

# ===== Epic 5 start =====

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)

# ===== End of Epic 5  =====

# ===== Epic 6 Story 1 =====

from sklearn.linear_model import LinearRegression

reg = LinearRegression()

reg.fit(x_train, y_train)

# ===== Epic 6 Story 1  end =====

# ===== Epic 6 Story 2 =====

y_pred = reg.predict(x_test)

print(y_pred)
print(y_test)
# ===== Epic 6 Story 2  end =====
# ===== Epic 7 - Saving the Model =====
import pickle

pickle.dump(reg, open("HDI.pkl", "wb"))

print("Model saved successfully!")

@app.route('/predict', methods=['POST'])
def predict():
    input_features = [float(x) for x in request.form.values()]
    features_value = np.array([input_features])

    features_name = [
    'Human Development Groups',
    'Human Development Index (1990)',
    'Human Development Index (1991)',
    'Human Development Index (1992)',
    'Life Expectancy at Birth (2020)'
        ]

    df = pd.DataFrame(features_value, columns=features_name)
    output = model.predict(df)  

    y_pred = float(output[0][0])
    y_pred = round(y_pred, 2)

    return render_template(
    "resultnew.html",
    prediction_text=str(y_pred)
    )




if __name__ == "__main__":
    app.run(debug=True)