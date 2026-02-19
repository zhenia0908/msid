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
import math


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

categorical_features = ['SEX', 'EDUCATION', 'MARRIAGE']  

for col in categorical_features:
    features_train[col] = features_train[col].astype(str)
    features_val[col] = features_val[col].astype(str)
    features_test[col] = features_test[col].astype(str)

numerical_features = [col for col in features.columns if col not in categorical_features]


simple_imputer = SimpleImputer(strategy='median')#заполняет пропущенные значения, второй среднее отклонение
std_scaler = StandardScaler()
pipe_num = Pipeline([('imputer', simple_imputer), ('scaler', std_scaler)])

res_num = pipe_num.fit_transform(features_train.drop(['SEX', 'MARRIAGE','EDUCATION'], axis=1))

res_df_num = pd.DataFrame(res_num, 
columns=pipe_num['scaler'].get_feature_names_out(features.drop(['SEX','MARRIAGE','EDUCATION'], axis=1).columns))
res_df_num
res_df_num.info()

#category
features_train['SEX'] = features_train['SEX'].astype(str)
features_train['MARRIAGE'] = features_train['MARRIAGE'].astype(str)
features_train['EDUCATION'] = features_train['EDUCATION'].astype(str)

s_imputer = SimpleImputer(strategy='constant', fill_value='unknown')
ohe_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first')
pipe_cat = Pipeline([('imputer', s_imputer), ('encoder', ohe_encoder)])

res_cat = pipe_cat.fit_transform(features_train[['SEX','MARRIAGE','EDUCATION']])

res_df_cat = pd.DataFrame(res_cat, columns=pipe_cat.get_feature_names_out())
res_df_cat

col_transformer = ColumnTransformer([('num_preproc', pipe_num, numerical_features),
                                     ('cat_preproc', pipe_cat, categorical_features)])
res = col_transformer.fit_transform(features_train)

#zad4
def mse_cost(x, y, theta):
    return (1 / (2 * len(y))) * np.sum(pow((x.dot(theta)) - y),2)
    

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

def regression_gradient(x, y, theta, learning=0.01, iters=1000, showIt=False):
    history = []
    for i in range(iters):
        gradient = (1 / len(y)) * x.T.dot(x.dot(theta) - y)
        theta = theta - learning * gradient
        cost = mse_cost(x, y, theta)
        history.append(cost)

        if showIt and i % 100 == 0:
            print(f"Iteration {i}: Cost {cost}")

    return theta, history


#print
res_df = pd.DataFrame(res, columns = [x.split('__')[-1] for x in col_transformer.get_feature_names_out()])
res_df
model = Ridge()

final_pipe = Pipeline([('preproc', col_transformer),
                       ('model', model)])
final_pipe.fit(features_train, target_train)
preds_train = final_pipe.predict(features_train)
preds_val = final_pipe.predict(features_val)
preds_test = final_pipe.predict(features_test)

rmse_train = mean_squared_error(target_train, preds_train) ** 0.5
rmse_val = mean_squared_error(target_val, preds_val) ** 0.5
rmse_test = mean_squared_error(target_test, preds_test) ** 0.5

print(f"Ridge rmse: Training: {rmse_train}, Evaluation: {rmse_val}, Testing: {rmse_test}")


model_tree = DecisionTreeRegressor(random_state=38)

pipe_tree = Pipeline([
    ('preproc', col_transformer),
    ('model', model_tree)
])
pipe_tree.fit(features_train, target_train)
preds_tree_train = pipe_tree.predict(features_train)
preds_tree_val = pipe_tree.predict(features_val)
preds_tree_test = pipe_tree.predict(features_test)

rmse_tree_train = mean_squared_error(target_train, preds_tree_train) ** 0.5
rmse_tree_val = mean_squared_error(target_val, preds_tree_val) ** 0.5
rmse_tree_test = mean_squared_error(target_test, preds_tree_test) ** 0.5

print(f"DecisionTree rmse: Traininig: {rmse_tree_train}, Evaluation: {rmse_tree_val}, Testing: {rmse_tree_test}")


model_svr = SVR()

pipe_svr = Pipeline([
    ('preproc', col_transformer),
    ('model', model_svr)
])
pipe_svr.fit(features_train, target_train)
preds_svr_train = pipe_svr.predict(features_train)
preds_svr_val = pipe_svr.predict(features_val)
preds_svr_test = pipe_svr.predict(features_test)

rmse_svr_train = mean_squared_error(target_train, preds_svr_train) ** 0.5
rmse_svr_val = mean_squared_error(target_val, preds_svr_val) ** 0.5
rmse_svr_test = mean_squared_error(target_test, preds_svr_test) ** 0.5

print(f"SVR rmse: Training: {rmse_svr_train}, Evaluation: {rmse_svr_val}, Testing: {rmse_svr_test}")

#regres
train = col_transformer.fit_transform(features_train)
val = col_transformer.transform(features_val)
test = col_transformer.transform(features_test)
theta = line_regression(train, target_train) 

pred_train = line_regression(train, target_train, predict=True, x_test=train, theta=theta)
pred_val = line_regression(val, target_val, predict=True, x_test=val, theta=theta)
pred_test = line_regression(test, target_test, predict=True, x_test=test, theta=theta)

rmse_train = mean_squared_error(target_train, pred_train) ** 0.5
rmse_val = mean_squared_error(target_val, pred_val) ** 0.5
rmse_test = mean_squared_error(target_test, pred_test) ** 0.5

print(f"Linear regression rmse: Training: {rmse_train}, Evaluation: {rmse_val}, Testing: {rmse_test}")

x_train = np.c_[np.ones((train.shape[0], 1)), train]
x_val = np.c_[np.ones((val.shape[0], 1)), val]
x_test = np.c_[np.ones((test.shape[0], 1)), test]

y_train = np.array(target_train)
y_val = np.array(target_val)
y_test = np.array(target_test)

theta_init = np.zeros(x_train.shape[1])

theta_gd, cost_history = regression_gradient(x_train, y_train, theta_init, learning=0.01, iters=1000, showIt=True)

pred_train_gd = x_train.dot(theta_gd)
pred_val_gd = x_val.dot(theta_gd)
pred_test_gd = x_test.dot(theta_gd)

rmse_train_gd = mean_squared_error(y_train, pred_train_gd) ** 0.5
rmse_val_gd = mean_squared_error(y_val, pred_val_gd) ** 0.5
rmse_test_gd = mean_squared_error(y_test, pred_test_gd) ** 0.5

print(f"Gradient Descent Linear Regression rmse: Training: {rmse_train_gd}, Validation: {rmse_val_gd}, Testing: {rmse_test_gd}")




