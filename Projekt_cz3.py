import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import KFold
from sklearn.linear_model import Lasso


import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
pd.set_option('display.max_columns',  8)

data = pd.read_csv('C://Users/Admin/Desktop/python/Projekt_cz2/UCI_Credit_Card.csv')
data.info()
print(data.describe())

target = data['AGE']
features = data.drop(['AGE'], axis=1)

features_temp, features_test, target_temp, target_test = train_test_split(features, target, test_size=0.2, random_state=44)

features_train, features_val, target_train, target_val = train_test_split(features_temp, target_temp, test_size=0.25, random_state=44)
# 60% train, 20% val, 20% test


simple_imputer = SimpleImputer(strategy='median')
std_scaler = StandardScaler()
pipe_num = Pipeline([('imputer', simple_imputer), ('scaler', std_scaler)])

res_num = pipe_num.fit_transform(features_train.drop(['SEX'], axis=1))

res_df_num = pd.DataFrame(res_num, 
columns=pipe_num['scaler'].get_feature_names_out(features.drop(['SEX'], axis=1).columns))
res_df_num
res_df_num.info()

#category
features_train['SEX'] = features_train['SEX'].astype(str)

s_imputer = SimpleImputer(strategy='constant', fill_value='unknown')
ohe_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
pipe_cat = Pipeline([('imputer', s_imputer), ('encoder', ohe_encoder)])

res_cat = pipe_cat.fit_transform(features_train[['SEX']])

res_df_cat = pd.DataFrame(res_cat, columns=pipe_cat.get_feature_names_out())
res_df_cat

col_transformer = ColumnTransformer([('num_preproc', pipe_num, [x for x in features.columns if features[x].dtype!='object']),
                                     ('cat_preproc', pipe_cat, [x for x in features.columns if features[x].dtype=='object'])])
res = col_transformer.fit_transform(features_train)

#zad4
def mse_cost(x, y, theta):
    return (1 / (2 * len(y))) * np.sum(((x.dot(theta)) - y) ** 2)
    

def line_regression(x, y, predict=False, x_test=None, theta=None):
    x_beas = np.c_[np.ones((x.shape[0], 1)), x]
    if not predict:
        theta = np.linalg.inv(x_beas.T.dot(x_beas)).dot(x_beas.T).dot(y)
        return theta
    else:
        if x_test is None:
            raise ValueError("x_test can't be None.")
        if theta is None:
            raise ValueError("theta can't be None.")
        pred = np.c_[np.ones((x_test.shape[0], 1)), x_test]  
        return pred.dot(theta) 





kf = KFold(n_splits=3, shuffle=True, random_state=42)

rmse_train_scores_no_poly = []
rmse_val_scores_no_poly = []

for fold, (train, val) in enumerate(kf.split(features, target), start=1):
    x_train, x_val = features.iloc[train], features.iloc[val]
    y_train, y_val = target.iloc[train], target.iloc[val]

    x_train_proc = col_transformer.fit_transform(x_train)
    x_val_proc = col_transformer.transform(x_val)

    theta = line_regression(x_train_proc, y_train.values)

    pred_train = line_regression(x_train_proc, y_train.values, predict=True, x_test=x_train_proc, theta=theta)
    pred_val = line_regression(x_val_proc, y_val.values, predict=True, x_test=x_val_proc, theta=theta)

    rmse_train = mean_squared_error(y_train, pred_train) ** 0.5
    rmse_val = mean_squared_error(y_val, pred_val) ** 0.5

    rmse_train_scores_no_poly.append(rmse_train)
    rmse_val_scores_no_poly.append(rmse_val)

    print(f"[No Poly] Fold {fold}: Train RMSE = {rmse_train}, Validation RMSE = {rmse_val}")

print(f"\n[No Poly] Average Train RMSE: {np.mean(rmse_train_scores_no_poly)} ")
print(f"[No Poly] Average Validation RMSE: {np.mean(rmse_val_scores_no_poly)} ")





kf = KFold(n_splits=3, shuffle=True, random_state=42)

poly = PolynomialFeatures(degree=2, include_bias=False)

rmse_train_scores = []
rmse_val_scores = []

for fold, (train, val) in enumerate(kf.split(features, target), start=1):

    x_train, x_val = features.iloc[train], features.iloc[val]
    y_train, y_val = target.iloc[train], target.iloc[val]

   
    x_train_proc = col_transformer.fit_transform(x_train)
    x_val_proc = col_transformer.transform(x_val)

    
    x_train_poly = poly.fit_transform(x_train_proc)
    x_val_poly = poly.transform(x_val_proc)

    
    theta = line_regression(x_train_poly, y_train.values)

  
    pred_train = line_regression(x_train_poly, y_train.values, predict=True, x_test=x_train_poly, theta=theta)
    pred_val = line_regression(x_val_poly, y_val.values, predict=True, x_test=x_val_poly, theta=theta)

   
    rmse_train = mean_squared_error(y_train, pred_train) ** 0.5
    rmse_val = mean_squared_error(y_val, pred_val) ** 0.5

    rmse_train_scores.append(rmse_train)
    rmse_val_scores.append(rmse_val)
    print(f"Fold {fold}: Train RMSE = {rmse_train}, Validation RMSE = {rmse_val}")

print(f"\nAverage Train RMSE: {np.mean(rmse_train_scores)} ")
print(f"Average Validation RMSE: {np.mean(rmse_val_scores)} ")

def mse_cost(x, y, theta):
    return (1 / (2 * len(y))) * np.sum(((x @ theta) - y) ** 2)

train = col_transformer.fit_transform(features_train)
val = col_transformer.transform(features_val)

x_train_bias = np.c_[np.ones((train.shape[0], 1)), train]
x_val_bias = np.c_[np.ones((val.shape[0], 1)), val]

y_train_arr = np.array(target_train)
y_val_arr = np.array(target_val)
theta = np.zeros(x_train_bias.shape[1])
learning_rate = 0.01
iters = 1000

train_costs = []
val_costs = []

for i in range(iters):
    gradient = (1 / len(y_train_arr)) * x_train_bias.T @ (x_train_bias @ theta - y_train_arr)
    theta = theta - learning_rate * gradient

    train_cost = mse_cost(x_train_bias, y_train_arr, theta)
    val_cost = mse_cost(x_val_bias, y_val_arr, theta)

    train_costs.append(train_cost)
    val_costs.append(val_cost)

    if i % 100 == 0:
        print(f"Iter {i}: Train MSE = {train_cost:.4f}, Val MSE = {val_cost:.4f}")

plt.title('cost function')
plt.scatter(range(len(train_costs)), train_costs, label='Train MSE', color='blue', s=5)
plt.scatter(range(len(val_costs)), val_costs, label='Val MSE', color='orange', s=5)
plt.xlabel('epoch')
plt.ylabel('mse cost')
plt.legend()
plt.grid(True)
plt.show()

theta_ridge = np.zeros(x_train_bias.shape[1])
train_costs_ridge = []
val_costs_ridge = []
alpha = 0.1  

for i in range(iters):
    reg_term = alpha * np.r_[0, theta_ridge[1:]]  
    gradient = (1 / len(y_train_arr)) * x_train_bias.T @ (x_train_bias @ theta_ridge - y_train_arr) + reg_term
    theta_ridge = theta_ridge - learning_rate * gradient

    train_cost = mse_cost(x_train_bias, y_train_arr, theta_ridge)
    val_cost = mse_cost(x_val_bias, y_val_arr, theta_ridge)

    train_costs_ridge.append(train_cost)
    val_costs_ridge.append(val_cost)
    if i % 100 == 0:
        print(f"Iter {i}: Train MSE = {train_cost:.4f}, Val MSE = {val_cost:.4f}")


theta_lasso = np.zeros(x_train_bias.shape[1])
train_costs_lasso = []
val_costs_lasso = []
alpha = 0.1

for i in range(iters):
    reg_term = alpha * np.r_[0, np.sign(theta_lasso[1:])]
    gradient = (1 / len(y_train_arr)) * x_train_bias.T @ (x_train_bias @ theta_lasso - y_train_arr) + reg_term
    theta_lasso = theta_lasso - learning_rate * gradient

    train_cost = mse_cost(x_train_bias, y_train_arr, theta_lasso)
    val_cost = mse_cost(x_val_bias, y_val_arr, theta_lasso)

    train_costs_lasso.append(train_cost)
    val_costs_lasso.append(val_cost)
    if i % 100 == 0:
        print(f"Iter {i}: Train MSE = {train_cost:.4f}, Val MSE = {val_cost:.4f}")

#print("NoReg:", theta)
#print("Ridge:", theta_ridge)
#print("Lasso:", theta_lasso)

feature_names = col_transformer.get_feature_names_out()
feature_names = np.insert(col_transformer.get_feature_names_out(), 0, "Bias")
weights_df = pd.DataFrame({
    'Feature': feature_names,
    'NoReg': theta,
    'Ridge': theta_ridge,
    'Lasso': theta_lasso
})
weights_df['abs_NoReg'] = np.abs(weights_df['NoReg'])
weights_df = weights_df.sort_values(by='abs_NoReg', ascending=False).drop(columns='abs_NoReg')

print(weights_df.to_string(index=False))