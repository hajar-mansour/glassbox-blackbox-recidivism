Run: final
Python 3.13.9 | scikit-learn 1.8.0 | xgboost 3.2.0 | interpret 0.7.8 | pandas 2.3.3 | numpy 2.3.5
Seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], outer folds per seed: 5, inner folds: 5, random_state: 42
Outer CV stratified on target x gender; inner CV stratified on target
Logistic Regression: {'model__C': [0.001, 0.01, 0.1, 1.0, 10.0], 'model__l1_ratio': [0, 1]}
XGBoost: {'model__n_estimators': [100, 200, 400, 800], 'model__max_depth': [2, 3, 4, 6], 'model__learning_rate': [0.02, 0.05, 0.1, 0.3], 'model__min_child_weight': [1, 10, 30, 100, 300]}
EBM: {'model__learning_rate': [0.005, 0.015, 0.05, 0.1, 0.2]}
EBM fixed settings: interactions = 10, min_samples_leaf = 4 (default)
