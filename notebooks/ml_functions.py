import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

features = ['momentum', 'volatility', 'log_price', 'rel_size', 'roa', 'profit_margin',
            'leverage', 'cash_ratio', 'capex_ratio', 'rd_intensity', 'RD_missing',
            'asset_growth', 'sales_growth']

def add_variables(data):
    data['log_price'] = np.log(data['MthPrc'])
    data['rel_size'] = np.log(data['firm_cap'] / data['threshold'])
    return data



def split_and_winsorize(data, features):
    train = data[data['year'] <= 2010].copy().reset_index(drop=True)
    test = data[data['year'] >= 2015].copy()

    print(train.shape, train['Y'].sum(), train['Y'].mean())
    print(test.shape, test['Y'].sum(), test['Y'].mean())

    # Winsorize train and test with limits computed on train only
    cont = []
    for f in features:
        if f not in ['rel_size', 'RD_missing']:
            cont.append(f)

    low = train[cont].quantile(0.01)
    high = train[cont].quantile(0.99)


    train[cont] = train[cont].clip(low, high, axis=1)
    test[cont] = test[cont].clip(low, high, axis=1)

    return train, test

def make_folds(train):
    folds = []
    for val_year in [2008, 2009, 2010]:
        tr = train.index[train['year'] <= val_year - 5]
        va = train.index[train['year'] == val_year]
        folds.append((tr, va))
        print(val_year, len(tr), len(va))
    return folds

def fit_plain(train, features):
    plain = Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler()),
                      ('logit', LogisticRegression(penalty= None, max_iter=1000))])

    plain.fit(train[features], train['Y'])
    
    return plain

def fit_lasso(train, features, folds):
    lasso = Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler()),
                      ('logit', LogisticRegression(penalty='l1', solver='liblinear', max_iter=1000, random_state=42))])

    grid = {'logit__C': [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10] }

    search = GridSearchCV(lasso, grid, cv=folds, scoring='average_precision')
    search.fit(train[features], train['Y'])

    print(search.best_params_)
    
    return search 

def fit_rf(train, features, folds):
    rf = Pipeline([('impute', SimpleImputer(strategy='median')),
                   ('rf', RandomForestClassifier(n_estimators=300, random_state = 42, n_jobs = -1))])
    rf_grid = {'rf__max_depth': [4, 6, 8, None],
               'rf__min_samples_leaf': [20, 50, 100],
               'rf__max_features': ['sqrt', 0.5]}
    rf_search = GridSearchCV(rf, rf_grid, cv=folds, scoring='average_precision') 
    rf_search.fit(train[features], train['Y'])
    print(rf_search.best_params_, rf_search.best_score_)
    return rf_search


def metrics_table(test, models):
    
    rows = []
    for m in models:
        top5 = test.groupby('year')[m].rank(ascending=False, pct=True) <= 0.05
        found = (top5 & (test['Y'] == 1)).sum()
        rows.append({'model': m,
                     'PR-AUC': average_precision_score(test['Y'], test[m]),
                     'ROC-AUC': roc_auc_score(test['Y'], test[m]),
                     'precision_top5': found / top5.sum(),
                     'recall_top5': found / test['Y'].sum()})

    return pd.DataFrame(rows).round(3)

def bootstrap(test, models):
    rng = np.random.default_rng(42)
    firms = test['PERMCO'].unique()
    rows_of_firms = test.groupby('PERMCO').indices

    boot = []
    for b in range(500):
        picked = rng.choice(firms, size=len(firms), replace=True)
        idx = np.concatenate([rows_of_firms[f] for f in picked])
        sample = test.iloc[idx]
        boot.append({m: average_precision_score(sample['Y'], sample[m]) for m in models})
    boot = pd.DataFrame(boot)
    return boot

def bootstrap_differences(boot, pairs):
    rows = []
    for a,b in pairs:
        diff=boot[a] - boot[b]
        rows.append({'comparison': a + ' - ' + b,
                     'difference': diff.mean(),
                     'lower': diff.quantile(0.025),
                     'upper': diff.quantile(0.975)})
    return pd.DataFrame(rows).round(3)

def coefficients(plain, lasso, features):
    coef = pd.DataFrame({
        'plain': plain.named_steps['logit'].coef_[0],
        'lasso': lasso.best_estimator_.named_steps['logit'].coef_[0],
        }, index=features)

    coef['odds_ratio'] = np.exp(coef['lasso'])
    return coef.round(3).sort_values('lasso', key=abs, ascending=False)

def performance_by_year(test):
    by_year = test.groupby('year').apply(lambda x: pd.Series({
        'firms':   len(x),
        'winners': x['Y'].sum(),
        'size_only': average_precision_score(x['Y'], x['p_size']),
        'lasso':     average_precision_score(x['Y'], x['p_lasso']),
        'no_size':   average_precision_score(x['Y'], x['p_nosize']),
    }), include_groups=False)
    
    return by_year.round(3)


def rf_importance(rf_search, features):
    importance = pd.Series(rf_search.best_estimator_.named_steps['rf'].feature_importances_,
                           index=features).sort_values(ascending=False)
    
    return importance.round(3)
   




    





    