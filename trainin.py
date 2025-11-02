# Full end-to-end training + evaluation script (faster settings)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_curve, auc, precision_recall_curve, average_precision_score)
from sklearn.calibration import calibration_curve
from sklearn.utils import shuffle
import joblib

RANDOM_STATE = 42


# 1) Load
df = pd.read_csv("final.csv")
df['placed_bin'] = df['placed'].map({'Yes':1, 'No':0})
df = shuffle(df, random_state=RANDOM_STATE).reset_index(drop=True)

# 2) Features & split
FEATURES = ['college_tier','cgpa','internship','num_certifications','num_backlogs','num_projects']
X = df[FEATURES]; y = df['placed_bin']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

# 3) Preprocessing
categorical_cols = ['college_tier','internship']
numeric_cols = ['cgpa','num_certifications','num_backlogs','num_projects']
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),

    ('num', StandardScaler(), numeric_cols)
])

# 4) Models (faster settings)
models = {
    'LogisticRegression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    'RandomForest': RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=100, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(random_state=RANDOM_STATE, n_estimators=100)
}
pipelines = {name: Pipeline([('pre', preprocessor), ('clf', model)]) for name, model in models.items()}

# 5) CV (4-fold to speed up) + train
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
cv_results = {}
for name, pipe in pipelines.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
    cv_results[name] = scores
    print(f"{name} CV accuracy: mean={scores.mean():.4f}, std={scores.std():.4f}")
    pipe.fit(X_train, y_train)

# 6) Evaluate on test set and plot (matplotlib only)
def plot_confusion(cm, title):
    plt.figure(figsize=(4,3))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title); plt.xlabel('Predicted'); plt.ylabel('True')
    plt.xticks([0,1], ['No','Yes']); plt.yticks([0,1],['No','Yes'])
    for (i,j),v in np.ndenumerate(cm): plt.text(j,i,int(v),ha='center',va='center')
    plt.colorbar(); plt.tight_layout(); plt.show()

for name, pipe in pipelines.items():
    print(f"\n--- {name} ---")
    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:,1] if hasattr(pipe.named_steps['clf'], 'predict_proba') else None
    acc = accuracy_score(y_test, y_pred)
    print("Test accuracy:", round(acc,4))
    print(classification_report(y_test, y_pred, target_names=['No','Yes']))
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion(cm, f"Confusion Matrix - {name}")

    if proba is not None:
        fpr,tpr,_ = roc_curve(y_test, proba)
        roc_auc = auc(fpr,tpr)
        print("ROC AUC:", round(roc_auc,4))
        plt.figure(); plt.plot(fpr,tpr); plt.plot([0,1],[0,1],'--'); plt.title(f"ROC - {name} AUC={roc_auc:.3f}")
        plt.xlabel('FPR'); plt.ylabel('TPR'); plt.tight_layout(); plt.show()

        precision, recall, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        print("Average precision (AP):", round(ap,4))
        plt.figure(); plt.plot(recall, precision); plt.title(f'Precision-Recall - {name} AP={ap:.3f}')
        plt.xlabel('Recall'); plt.ylabel('Precision'); plt.tight_layout(); plt.show()

        prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=5)
        plt.figure(); plt.plot(prob_pred, prob_true, marker='o'); plt.plot([0,1],[0,1],'--')
        plt.title(f'Calibration - {name}'); plt.xlabel('Mean pred prob'); plt.ylabel('Fraction positives'); plt.tight_layout(); plt.show()

# 7) Feature importances (for tree models)
def get_feature_names(preproc):
    cat = preproc.named_transformers_['cat']
    cat_names = []
    if hasattr(cat, 'categories_'):
        for col, cats in zip(categorical_cols, cat.categories_):
            cat_names += [f"{col}__{c}" for c in cats]
    return cat_names + numeric_cols

feature_names = get_feature_names(pipelines['RandomForest'].named_steps['pre'])
for tree_name in ['RandomForest','GradientBoosting']:
    clf = pipelines[tree_name].named_steps['clf']
    if hasattr(clf, 'feature_importances_'):
        fi = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)
        print(f"\nTop features - {tree_name}:\n", fi.head(8))
        plt.figure(figsize=(8,3)); plt.bar(fi.index[:8], fi.values[:8]); plt.xticks(rotation=45, ha='right')
        plt.title(f"Feature importances - {tree_name}"); plt.tight_layout(); plt.show()

# 8) Summary table
rows = []
for name in pipelines:
    rows.append({'model':name, 'cv_mean':cv_results[name].mean(), 'cv_std':cv_results[name].std()})
summary_df = pd.DataFrame(rows).sort_values('cv_mean', ascending=False).reset_index(drop=True)
print("\nModel comparison:\n", summary_df)

# 9) Custom example test
custom = {'college_tier':'tier3','cgpa':8.2,'internship':'Yes','num_certifications':8,'num_backlogs':0,'num_projects':6}
custom_df = pd.DataFrame([custom])
print("\nCustom example:", custom)
for name, pipe in pipelines.items():
    pred = pipe.predict(custom_df)[0]
    prob = pipe.predict_proba(custom_df)[0,1] if hasattr(pipe.named_steps['clf'],'predict_proba') else None
    print(name, "->", "Placed" if pred==1 else "Not Placed", f"prob={prob:.3f}" if prob is not None else "")

# 10) Optionally save the best pipeline (uncomment)
best_model_name = summary_df.loc[0, 'model']
best_pipe = pipelines[best_model_name]
# joblib.dump(best_pipe, '/mnt/data/best_placement_model.pkl')
# print("Saved best model to /mnt/data/best_placement_model.pkl")
