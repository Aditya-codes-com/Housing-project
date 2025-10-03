import numpy as np 
import pandas as pd 
from sklearn.model_selection import StratifiedShuffleSplit 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.pipeline import Pipeline 
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score

# load the data first
housing = pd.read_csv("housing.csv")

# Create a stratified test set based on income category
housing["income_cat"] = pd.cut(
    housing["median_income"] , 
    bins = [0, 1.5, 3.0, 4.5, 6.0, np.inf] ,
    labels = [1,2,3,4,5]
)

split = StratifiedShuffleSplit(n_splits = 1 ,test_size = 0.2 , random_state = 42)

for train_index , test_index in split.split(housing , housing["income_cat"]):
    train_set = housing.loc[train_index].drop("income_cat" , axis = 1)
    test_set = housing.loc[test_index].drop("income_cat" , axis = 1)

# make a copy of the original training data
housing = train_set.copy()

housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value" , axis = 1)

# seperate the numerical and categorical attributes
num_atribs = housing.drop("ocean_proximity" , axis =1).columns.tolist()

cat_atribs = ["ocean_proximity"]


# making pipelines
#numeric pipelines
num_pipeline = Pipeline([
    ("imputer" , SimpleImputer(strategy = "median")),
    ("scaler" , StandardScaler()),
])

# Categorical pipeline
cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
 
# Full pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_atribs),
    ("cat", cat_pipeline, cat_atribs),
])
 
# 6. Transform the data
housing_prepared = full_pipeline.fit_transform(housing)
 
# housing_prepared is now a NumPy array ready for training
print(housing_prepared.shape)

# linear regression tree
lin_reg = LinearRegression()
lin_reg.fit( housing_prepared , housing_labels)

# decision tree
tree_reg = DecisionTreeRegressor()
tree_reg.fit(housing_prepared , housing_labels)

# random forest tree
forest_reg = RandomForestRegressor()
forest_reg.fit(housing_prepared , housing_labels)

# predict using training data
lin_preds = lin_reg.predict(housing_prepared)
tree_preds = tree_reg.predict(housing_prepared)
forest_preds = forest_reg.predict(housing_prepared)

#Calculate RMSE
# lin_rmse = mean_squared_error(housing_labels, lin_preds, squared=False)
# tree_rmse = mean_squared_error(housing_labels, tree_preds, squared=False)
# forest_rmse = mean_squared_error(housing_labels, forest_preds, squared=False)

# using cross validation RMSE method as decision tree is giving 0 error(over fitting of training data)
lin_rmse = -cross_val_score(lin_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
tree_rmse = -cross_val_score(tree_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
forest_rmse = -cross_val_score(forest_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)


print("Linear Regression RMSE:", lin_rmse)
print("Decision Tree RMSE:", tree_rmse)
print("Random Forest RMSE:", forest_rmse)

