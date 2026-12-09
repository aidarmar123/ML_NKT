# =============================================================================
# CatBoost: прогноз фактов коррозии НКТ по данным скважин
# Протокол: 02_catboost.md
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, brier_score_loss, accuracy_score,
    classification_report, confusion_matrix
)
from catboost import CatBoostClassifier
import shap
import matplotlib.pyplot as plt

# ---------- 1. Загрузка данных ----------------------------------------------
train = pd.read_csv("train.csv")
valid = pd.read_csv("validation.csv")
test  = pd.read_csv("test.csv")

TARGET = "Факты выявления коррозии НКТ на скважине"

# ---------- 2. Разделение на признаки и целевую переменную ------------------
# ID-колонку исключаем — она не несёт физической информации о коррозии.
id_col = "Cкважина"

X_train = train.drop(columns=[id_col, TARGET])
y_train = train[TARGET]

X_valid = valid.drop(columns=[id_col, TARGET])
y_valid = valid[TARGET]

X_test  = test.drop(columns=[id_col, TARGET])
y_test  = test[TARGET]

# ---------- 3. Категориальные признаки --------------------------------------
# По протоколу: режим работы ЭЦН и диаметр НКТ — категории.
cat_cols = ["Режим работы ЭЦН", "Диаметр НКТ"]

# Приводим к строке и заполняем пропуски отдельной категорией.
for c in cat_cols:
    for df in (X_train, X_valid, X_test):
        df[c] = df[c].astype(str).fillna("missing")

# ---------- 4. Гиперпараметры (из 02_catboost.md) ---------------------------
cat_model = CatBoostClassifier(
    loss_function="Logloss",
    iterations=300,
    depth=4,
    learning_rate=0.04,
    l2_leaf_reg=5,
    cat_features=cat_cols,
    random_seed=31,
    verbose=False,
    allow_writing_files=False,
)

# ---------- 5. Обучение ------------------------------------------------------
cat_model.fit(X_train, y_train)

# ---------- 6. Прогнозы и метрики на валидации и тесте ----------------------
def evaluate(model, X, y, name):
    p = model.predict_proba(X)[:, 1]
    auc   = roc_auc_score(y, p)
    brier = brier_score_loss(y, p)
    y_hat = model.predict(X)
    acc   = accuracy_score(y, y_hat)
    print(f"[{name}] AUC-ROC = {auc:.4f} | Brier = {brier:.4f} | Accuracy = {acc:.4f}")
    return p

p_valid = evaluate(cat_model, X_valid, y_valid, "Validation")
p_test  = evaluate(cat_model, X_test,  y_test,  "Test")

print("\nОтчёт по тестовой выборке:")
print(classification_report(y_test, cat_model.predict(X_test)))
print("Матрица ошибок:")
print(confusion_matrix(y_test, cat_model.predict(X_test)))

# ---------- 7. Важность признаков (feature importance) ----------------------
imp = pd.Series(
    cat_model.get_feature_importance(),
    index=X_train.columns
).sort_values(ascending=False)

print("\nТоп-10 признаков по важности:")
print(imp.head(10).to_string())

# ---------- 8. SHAP-объяснения для инженера ---------------------------------
# Для Logloss SHAP выдаёт вклады в логарифм шансов.
explainer = shap.TreeExplainer(cat_model)
shap_values = explainer.shap_values(X_test)

# Средний вклад признаков (по модулю) — что в целом «двигает» прогноз.
shap.summary_plot(shap_values, X_test, show=False)
plt.title("SHAP summary (логарифм шансов коррозии)")
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
plt.show()

# Пример: объяснение конкретной ошибки (ложноположительный или ложноотрицательный случай).
y_pred_test = cat_model.predict(X_test).ravel()
fp_idx = np.where((y_pred_test == 1) & (y_test.values == 0))[0]
if len(fp_idx) > 0:
    idx = fp_idx[0]
    print(f"\nПример ложноположительного прогноза (индекс {idx}):")
    print(f"  Истинный класс: 0, Прогноз вероятности: {p_test[idx]:.4f}")
    print("  Вклады признаков (SHAP, log-odds):")
    contrib = pd.Series(shap_values[idx], index=X_test.columns)
    print(contrib.sort_values(ascending=False).head(8).to_string())
else:
    print("\nЛожноположительных прогнозов на тесте нет.")

# ---------- 9. Сохранение прогнозов на тесте --------------------------------
out = pd.DataFrame({
    id_col: test[id_col],
    "p_corrosion": p_test,
    "y_pred":      cat_model.predict(X_test).ravel(),
    "y_true":      y_test.values,
})
out.to_csv("catboost_predictions.csv", index=False)
print("\nПрогнозы сохранены в catboost_predictions.csv")