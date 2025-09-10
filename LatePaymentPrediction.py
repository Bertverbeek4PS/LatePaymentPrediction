#!/usr/bin/env python
# coding: utf-8

# ## AutoML Pyhton
# 
# New notebook

# In[ ]:


# =========================
# LatePayment Duration Model
# =========================
# Purpose:
# - Train a regression model to predict DurationOpenDays (days to pay) for invoices currently open (open=1),
#   using historical closed invoices (open=0) from lakehouse table BC_LatePaymentPrediction.
# - Save predictions for open invoices into lakehouse table BC_LatePaymentPrediction_Scored.
#
#
# -------------------------
# 0) Imports & runtime checks
# -------------------------
import sys, importlib
def _ensure(module_name, pip_name=None):
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        # Best-effort install without restarting kernel.
        # If your environment requires a restart after pip, rerun this cell after restart.
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or module_name])
        return importlib.import_module(module_name)

np     = _ensure("numpy")
pd     = _ensure("pandas")
mlflow = _ensure("mlflow")
skm    = _ensure("sklearn")
flaml  = _ensure("flaml", "flaml")
from flaml import AutoML
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from mlflow.models.signature import infer_signature

import pyspark.sql.functions as F

# -------------------------
# 1) Configuration
# -------------------------
SOURCE_TABLE            = "BC_LatePaymentPrediction"            # Silver source table
SCORED_TABLE            = "BC_LatePaymentPrediction_Scored"     # Scored output table (Delta)
EXPERIMENT_NAME         = "latepayment-duration-regression"
REGISTERED_MODEL_NAME   = "LatePaymentDurationModel"
RANDOM_SEED             = 42
TIME_BUDGET_SECONDS     = 400    # increase for a deeper search
VERBOSE                 = True

# -------------------------
# 2) Load data from lakehouse & basic cleanup
# -------------------------
if VERBOSE: print("Loading source table:", SOURCE_TABLE)
sdf = spark.table(SOURCE_TABLE)

sdf = (sdf
       .withColumn("postingDate", F.to_date("postingDate"))
       .withColumn("dueDate",     F.to_date("dueDate"))
       .withColumn("closedAtDate",F.to_date("closedAtDate"))
       .withColumn("open",        F.col("open").cast("int"))
       .withColumn("amountLCY",   F.col("amountLCY").cast("double"))
       .withColumn("remainingAmtLCY", F.col("remainingAmtLCY").cast("double"))
       .withColumn("customerNo",  F.col("customerNo").cast("string"))
       .withColumn("DurationOpenDays", F.col("DurationOpenDays").cast("double"))
)

# Leak-safe features available at posting time
sdf = (sdf
       .withColumn("term_days", F.datediff(F.col("dueDate"), F.col("postingDate")))
       .withColumn("posting_month", F.month("postingDate"))
       .withColumn("posting_dow",   F.dayofweek("postingDate"))    # 1=Sun..7=Sat
)

# -------------------------
# 3) Build training set (closed only) + sanity check on label
# -------------------------
label_col = "DurationOpenDays"
train_sdf = sdf.filter((F.col("open")==0) & F.col(label_col).isNotNull())

# Optional sanity check: DurationOpenDays == (closedAtDate - postingDate)
train_check = train_sdf.withColumn("DurationOpenDays_calc", F.datediff("closedAtDate","postingDate"))
mismatches = train_check.filter(F.col("DurationOpenDays_calc") != F.col(label_col)).count()
if VERBOSE: print(f"Label sanity: mismatches = {mismatches} (expected 0)")

# Per-customer historical stats (computed ONLY on closed rows)
cust_stats = (train_sdf
              .groupBy("customerNo")
              .agg(
                  F.avg(label_col).alias("cust_avg_duration"),
                  F.stddev_pop(label_col).alias("cust_std_duration"),
                  F.count("*").alias("cust_n_closed")
              ))

train_feat_sdf = (train_sdf
                  .join(cust_stats, on="customerNo", how="left")
                  .fillna({"cust_std_duration": 0.0})
                 )

base_features = ["amountLCY","term_days","posting_month","posting_dow",
                 "cust_avg_duration","cust_std_duration","cust_n_closed"]
id_and_keys   = ["entryNo","customerNo"]

train_cols = id_and_keys + base_features + [label_col]
train_pdf = train_feat_sdf.select(*train_cols).toPandas()

if train_pdf.empty:
    raise ValueError("No training data found (open=0 with non-null DurationOpenDays).")

# Robust typing and NA handling
train_pdf["customerNo"] = train_pdf["customerNo"].astype(str)
for c in base_features + [label_col]:
    train_pdf[c] = pd.to_numeric(train_pdf[c], errors="coerce")
train_pdf[base_features] = train_pdf[base_features].fillna(0)
train_pdf = train_pdf.dropna(subset=[label_col])

# Encode customer key to a stable integer index (avoids categorical dtype quirks)
cust2idx = {c:i for i,c in enumerate(train_pdf["customerNo"].unique(), start=1)}
train_pdf["customerNo_idx"] = train_pdf["customerNo"].map(cust2idx).fillna(0).astype(int)

feature_cols = base_features + ["customerNo_idx"]

X_df = train_pdf[feature_cols].copy()
y    = train_pdf[label_col].to_numpy()  # ensure 1-D to avoid '.dtype' errors on DataFrame

# Split and pass as numpy arrays (robust for FLAML & base learners)
X_train_df, X_val_df, y_train, y_val = train_test_split(
    X_df, y, test_size=0.2, random_state=RANDOM_SEED
)
X_train = X_train_df.values
X_val   = X_val_df.values
if VERBOSE: print("Train/val shapes:", X_train.shape, y_train.shape, X_val.shape, y_val.shape)

# -------------------------
# 4) AutoML training (FLAML) & evaluation
# -------------------------
automl = AutoML()
aml_settings = {
    "task": "regression",
    "time_budget": TIME_BUDGET_SECONDS,
    "metric": "rmse",
    "seed": RANDOM_SEED
}
if VERBOSE: print("Starting AutoML training...")
automl.fit(X_train=X_train, y_train=y_train, **aml_settings)

pred_val = automl.predict(X_val)
rmse = mean_squared_error(y_val, pred_val, squared=False)
mae  = mean_absolute_error(y_val, pred_val)
if VERBOSE:
    print("Best estimator:", automl.best_estimator)
    print(f"Holdout RMSE={rmse:.2f}, MAE={mae:.2f}")

# -------------------------
# 5) Log & register model in MLflow
# -------------------------
if VERBOSE: print("Logging & registering model to MLflow...")
mlflow.set_experiment(EXPERIMENT_NAME)
with mlflow.start_run(run_name="flaml-regression") as run:
    signature = infer_signature(X_val_df, pred_val)
    mlflow.log_metric("rmse_holdout", float(rmse))
    mlflow.log_metric("mae_holdout",  float(mae))
    mlflow.log_param("features", ",".join(feature_cols))
    mlflow.log_param("seed", RANDOM_SEED)
    mlflow.log_param("time_budget", TIME_BUDGET_SECONDS)
    mlflow.log_param("best_estimator", automl.best_estimator)

    import mlflow.sklearn
    mlflow.sklearn.log_model(
        automl.model, "model", signature=signature,
        registered_model_name=REGISTERED_MODEL_NAME
    )
if VERBOSE: print("Model registered as:", REGISTERED_MODEL_NAME)

# -------------------------
# 6) Score open invoices, compute baseline, and write to lakehouse
# -------------------------
if VERBOSE: print("Scoring open invoices and writing predictions back to lakehouse...")
score_sdf = sdf.filter(F.col("open")==1)

# Join per-customer stats; provide robust defaults for unseen customers
global_avg = float(train_pdf[label_col].mean()) if len(train_pdf) else 0.0
score_feat_sdf = (score_sdf
                  .join(cust_stats, on="customerNo", how="left")
                  .fillna({"cust_avg_duration": global_avg,
                           "cust_std_duration": 0.0,
                           "cust_n_closed": 0})
                 )

score_cols = id_and_keys + ["postingDate"] + base_features
score_pdf = score_feat_sdf.select(*score_cols).toPandas()

# Same transforms as train
score_pdf["customerNo"] = score_pdf["customerNo"].astype(str)
for c in base_features:
    score_pdf[c] = pd.to_numeric(score_pdf[c], errors="coerce")
score_pdf[base_features] = score_pdf[base_features].fillna(0)

# Apply the training mapping (unseen -> 0)
score_pdf["customerNo_idx"] = score_pdf["customerNo"].map(cust2idx).fillna(0).astype(int)

# Predict (ensure numpy arrays to avoid dtype issues)
scores = automl.predict(score_pdf[feature_cols].values)
scores = np.maximum(0, np.round(scores).astype(int))   # non-negative integer days

# Simple baseline: per-customer historical mean from training
cust_avg_series = train_pdf.groupby("customerNo")[label_col].mean()
baseline_days = score_pdf["customerNo"].map(cust_avg_series).fillna(global_avg)
baseline_days = np.maximum(0, np.round(baseline_days).astype(int))

# Expected close date from postingDate + predicted days
expected_close = score_pdf["postingDate"] + pd.to_timedelta(scores, unit="D")

pred = pd.DataFrame({
    "entryNo": score_pdf["entryNo"].astype("Int64", errors="ignore"),
    "customerNo": score_pdf["customerNo"],
    "PredictedDurationOpenDays": scores,
    "BaselineCustomerAvg": baseline_days,
    "ExpectedCloseDate": expected_close
})

pred_sdf = spark.createDataFrame(pred)
pred_sdf.write.mode("overwrite").saveAsTable(SCORED_TABLE)

if VERBOSE:
    print(f"Predictions written to table: {SCORED_TABLE}")
    display(spark.table(SCORED_TABLE).limit(10))

