import pathlib, textwrap, json, os, sys, datetime, pytz, inspect

script_path = pathlib.Path("/mnt/data/cfc_forecaster.py")

script_content = textwrap.dedent("""\
    #!/usr/bin/env python3
    \"\"\"Continuous‑time CfC forecaster for GPU‑power traces
    -----------------------------------------------------------------
    * Expects a CSV named ``Shuffled_LLMs.csv`` in the working directory
      with:
          • index column  : ``second``
          • value column  : ``Avg GPU Power (W)``
    * Outputs artefacts to ``./output``:
          • cfc_forecaster.h5          – trained Keras model
          • power_scaler.pkl           – fitted MinMaxScaler
          • test_set_forecasts.csv     – test‑set predictions (true vs forecast)
    -----------------------------------------------------------------
    Usage
    -----
        $ python cfc_forecaster.py
    Requirements
    ------------
        pip install pandas numpy scikit‑learn tensorflow ncps joblib matplotlib
    \"\"\"

    import os
    import sys
    from datetime import datetime
    import joblib
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.model_selection import train_test_split

    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, InputLayer
    from ncps.tf import CfC  # Continuous‑time cell from Neural Circuit Policies

    # ----------------------------------------------------------------------
    # 0.  House‑keeping
    # ----------------------------------------------------------------------
    os.makedirs(\"output\", exist_ok=True)
    print(f\"[info] Working directory : {os.getcwd()}\")
    print(f\"[info] Python executable : {sys.executable}\")
    print(f\"[info] Script started   : {datetime.now().isoformat(timespec='seconds')}\")\n

    # ----------------------------------------------------------------------
    # 1.  Load data
    # ----------------------------------------------------------------------
    CSV_FNAME = \"Shuffled_LLMs.csv\"

    try:
        df = pd.read_csv(CSV_FNAME, index_col=\"second\")
    except FileNotFoundError as exc:
        sys.exit(f\"❌ Cannot find {CSV_FNAME}. Place it next to this script and rerun.\")

    y_raw = df[\"Avg GPU Power (W)\"] * 20_000
    print(f\"[info] Loaded {len(df):,} rows → scaled by ×20 000\")

    # Quick look
    plt.figure(figsize=(14, 4))
    y_raw.plot(title=\"Raw GPU‑power series (scaled ×20 000)\")
    plt.tight_layout()
    plt.savefig(\"output/raw_series.png\")
    plt.close()

    # ----------------------------------------------------------------------
    # 2.  Scaling
    # ----------------------------------------------------------------------
    scaler = MinMaxScaler()
    y_scaled = scaler.fit_transform(y_raw.values.reshape(-1, 1)).flatten()
    joblib.dump(scaler, \"output/power_scaler.pkl\")

    # ----------------------------------------------------------------------
    # 3.  Build supervised dataset
    # ----------------------------------------------------------------------
    LOOKBACK = 100
    HORIZON  = 1

    def build_lagged(data, lookback, horizon):
        X, Y = [], []
        for t in range(len(data) - lookback - horizon + 1):
            X.append(data[t : t + lookback])
            Y.append(data[t + lookback : t + lookback + horizon])
        return np.asarray(X), np.asarray(Y)

    X, Y = build_lagged(y_scaled, LOOKBACK, HORIZON)
    X = X[..., np.newaxis]  # add channel dim → (N, time, features)

    # ----------------------------------------------------------------------
    # 4.  Train/val/test split
    # ----------------------------------------------------------------------
    train_end = int(len(X) * 0.65)
    val_end   = int(len(X) * 0.80)

    X_train, Y_train = X[:train_end],         Y[:train_end]
    X_val,   Y_val   = X[train_end:val_end],  Y[train_end:val_end]
    X_test,  Y_test  = X[val_end:],           Y[val_end:]

    print(f\"[info] Split shapes  – train:{X_train.shape}, "
          f"val:{X_val.shape}, test:{X_test.shape}\")

    # ----------------------------------------------------------------------
    # 5.  Define CfC model
    # ----------------------------------------------------------------------
    model = Sequential([
        InputLayer(input_shape=(LOOKBACK, 1)),
        CfC(return_sequences=False),
        Dense(HORIZON)
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-2),
                  loss=\"mse\",
                  metrics=[tf.keras.metrics.RootMeanSquaredError()])
    model.summary(print_fn=lambda x: print(\"[model] \" + x))

    # ----------------------------------------------------------------------
    # 6.  Train
    # ----------------------------------------------------------------------
    history = model.fit(X_train, Y_train,
                        epochs=30,
                        batch_size=2048,
                        validation_data=(X_val, Y_val),
                        verbose=2)

    # ----------------------------------------------------------------------
    # 7.  Evaluate on test set
    # ----------------------------------------------------------------------
    Y_pred_test = model.predict(X_test, verbose=0)

    mse  = mean_squared_error(Y_test, Y_pred_test)
    rmse = np.sqrt(mse)
    print(f\"[result] Test RMSE = {rmse:.4f},   Test MSE = {mse:.4f}\")

    # ----------------------------------------------------------------------
    # 8.  Inverse‑scale predictions
    # ----------------------------------------------------------------------
    Y_test_orig = scaler.inverse_transform(Y_test).flatten()
    Y_pred_orig = scaler.inverse_transform(Y_pred_test).flatten()

    # ----------------------------------------------------------------------
    # 9.  Persist artefacts
    # ----------------------------------------------------------------------
    pd.DataFrame({'Actual': Y_test_orig, 'Forecast': Y_pred_orig})\\
      .to_csv(\"output/test_set_forecasts.csv\", index=False)

    model.save(\"output/cfc_forecaster.h5\")

    print(\"[✔] Saved: model, scaler, forecasts, and raw‑series plot in ./output/\")

    # ----------------------------------------------------------------------
    # 10. Extra metrics
    # ----------------------------------------------------------------------
    def grad_mae(series, preds):
        return mean_absolute_error(np.diff(series), np.diff(preds))

    def dir_acc(series, preds):
        return np.mean(np.sign(np.diff(series)) == np.sign(np.diff(preds)))

    metrics = {
        \"MAE\"    : round(mean_absolute_error(Y_test_orig, Y_pred_orig), 4),
        \"MSE\"    : round(mse, 4),
        \"GradMAE\": round(grad_mae(Y_test_orig, Y_pred_orig), 4),
        \"DirAcc\" : round(dir_acc(Y_test_orig, Y_pred_orig), 4),
    }

    print(\"[metrics]\")
    for k, v in metrics.items():
        print(f\"    {k:<8}: {v}\")

    print(\"[done]\", datetime.now().isoformat(timespec='seconds'))
    """)

# write the file
script_path.write_text(script_content)

print(f"Created script at {script_path}")

