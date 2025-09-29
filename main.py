#imports start
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
#imports end
data = pd.read_csv("train.csv")
#data preprocessing start
numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns
imputer = SimpleImputer(strategy='mean')  
data[numeric_cols] = imputer.fit_transform(data[numeric_cols])
categorical_cols = data.select_dtypes(include=['object']).columns
cat_imputer = SimpleImputer(strategy='most_frequent')
data[categorical_cols] = cat_imputer.fit_transform(data[categorical_cols])
le = LabelEncoder()
data["Sex"] = le.fit_transform(data["Sex"])
ohe = OneHotEncoder()
ticket_encoded = ohe.fit_transform(data[["Ticket"]]).toarray()
ticket_encoded_df = pd.DataFrame(ticket_encoded, columns=ohe.get_feature_names_out(["Ticket"]))
data = pd.concat([data, ticket_encoded_df], axis=1)
data = data.drop("Ticket", axis=1)
ohe2 = OneHotEncoder()
cabin_encoded = ohe2.fit_transform(data[["Cabin"]]).toarray()
cabin_encoded_df = pd.DataFrame(cabin_encoded, columns=ohe2.get_feature_names_out(["Cabin"]))
data = pd.concat([data, cabin_encoded_df], axis=1)
data = data.drop("Cabin", axis=1)
ohe3 = OneHotEncoder()
embarked_encoded = ohe3.fit_transform(data[["Embarked"]]).toarray()
embarked_encoded_df = pd.DataFrame(embarked_encoded, columns=ohe3.get_feature_names_out(["Embarked"]))
data = pd.concat([data, embarked_encoded_df], axis=1)
data = data.drop("Embarked", axis=1)
Y = data["Survived"]
X = data.drop(["PassengerId", "Name", "Survived"], axis=1)
#data preprocessing end
#try with lineer regression
from sklearn.linear_model import LogisticRegression
Lr = LogisticRegression(max_iter=1000)
Lr.fit(X, Y)







