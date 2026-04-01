import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import random, warnings, time, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, roc_curve
from imblearn.over_sampling import SMOTE
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title("Credit Card Fraud Detection using Stacked CNN + FPA Optimization")


st.sidebar.header("Settings")

DATA_PATH = st.sidebar.text_input("Dataset Path", r"E:\PROJECT FILE\credictcard.csv")
test_size = st.sidebar.slider("Test Size (fraction)", 0.1, 0.4, 0.2, 0.05)
pop_size = st.sidebar.slider("FPA Population", 3, 15, 6, 1)
iterations = st.sidebar.slider("FPA Iterations", 2, 10, 4, 1)
epochs_fpa = st.sidebar.slider("Epochs per FPA model", 1, 5, 2, 1)
epochs_final = st.sidebar.slider("Final CNN Epochs", 5, 50, 15, 5)

if st.sidebar.button("Run Model"):
    start_total = time.time()

    # ----------------------------
    # Load and preprocess
    # ----------------------------
    st.subheader("Loading Dataset...")
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.stop()

    # Use only 50% of dataset for faster execution
    df = df.sample(frac=0.5, random_state=42).reset_index(drop=True)

    if "Time" in df.columns:
        df.drop(columns=["Time"], inplace=True)
    if "Amount" in df.columns:
        df["Amount"] = StandardScaler().fit_transform(df[["Amount"]])

    st.write("Dataset Loaded:", df.shape)
    st.dataframe(df.head(10))

    X, y = df.drop("Class", axis=1), df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    smt = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smt.fit_resample(X_train, y_train)
    st.write("Balanced Train Shape:", X_train_bal.shape)

    def reshape(X):
        return np.asarray(X, np.float32).reshape((len(X), X.shape[1], 1))

    Xtr_cnn, Xte_cnn = reshape(X_train_bal), reshape(X_test)

    # ----------------------------
    # CNN Builder
    # ----------------------------
    def build_cnn(input_shape, f1=64, f2=128, f3=256, k=2, dense=128, drop=0.5, lr=1e-3):
        model = Sequential([
            Conv1D(f1, k, activation="relu", padding="same", input_shape=input_shape),
            MaxPooling1D(pool_size=2),
            BatchNormalization(),
            Conv1D(f2, k, activation="relu", padding="same"),
            MaxPooling1D(pool_size=2),
            BatchNormalization(),
            Conv1D(f3, k, activation="relu", padding="same"),
            MaxPooling1D(pool_size=2),
            BatchNormalization(),
            Flatten(),
            Dense(dense, activation="relu"),
            Dropout(drop),
            Dense(1, activation="sigmoid"),
        ])
        model.compile(optimizer=Adam(learning_rate=lr), loss="binary_crossentropy", metrics=["accuracy"])
        return model

    # ----------------------------
    # FPA Optimization
    # ----------------------------
    HYPER_BOUNDS = {
        "f1": (32, 128),
        "f2": (64, 256),
        "f3": (128, 256),
        "k": (1, 3),
        "dense": (64, 256),
        "drop": (0.2, 0.6),
        "lr": (1e-4, 5e-3),
        "batch": (32, 128),
    }

    def vec_to_params(v):
        p = {}
        for (k, (lo, hi)), x in zip(HYPER_BOUNDS.items(), v):
            val = lo + x * (hi - lo)
            p[k] = int(val) if k in ["f1", "f2", "f3", "dense", "k", "batch"] else float(val)
        return p

    # ----------------------------
    # Use subset of balanced data for FPA (faster)
    # ----------------------------
    subset_size = min(2000, len(X_train_bal))
    idx = np.random.choice(len(X_train_bal), subset_size, replace=False)
    X_fpa = X_train_bal.iloc[idx]   # use iloc for row selection
    y_fpa = y_train_bal.iloc[idx]
    Xtr_fpa = reshape(X_fpa)

    @st.cache_resource(show_spinner=False)
    def fitness(v):
        p = vec_to_params(v)
        model = build_cnn((Xtr_cnn.shape[1], 1), p["f1"], p["f2"], p["f3"], p["k"], p["dense"], p["drop"], p["lr"])
        model.fit(Xtr_fpa, y_fpa, epochs=epochs_fpa, batch_size=p["batch"], verbose=0)
        preds = model.predict(Xte_cnn, verbose=0).ravel()
        auc = roc_auc_score(y_test, preds)
        tf.keras.backend.clear_session()
        return auc

    def FPA(fit_fn, pop=8, iters=5, dim=len(HYPER_BOUNDS)):
        popu = np.random.rand(pop, dim)
        fit = np.array([fit_fn(v) for v in popu])
        best = popu[np.argmax(fit)].copy()
        bestf = max(fit)
        progress = st.progress(0)
        for t in range(iters):
            for i in range(pop):
                j, k = np.random.choice(pop, 2, False)
                new = popu[i] + np.random.rand(dim) * (popu[j] - popu[k])
                new = np.clip(new, 0, 1)
                nf = fit_fn(new)
                if nf > fit[i]:
                    popu[i], fit[i] = new, nf
                if nf > bestf:
                    best, bestf = new.copy(), nf
            progress.progress((t + 1) / iters)
        return best, bestf

    st.subheader("Running FPA Optimization...")
    best_vec, best_auc = FPA(fitness, pop=pop_size, iters=iterations)
    best_params = vec_to_params(best_vec)
    st.success(f"Best AUC found by FPA: {best_auc:.4f}")
    st.write("Best Hyperparameters:", best_params)

    # ----------------------------
    # Final Model Training
    # ----------------------------
    st.subheader("Training Final CNN Model...")
    final_model = build_cnn((Xtr_cnn.shape[1], 1), best_params["f1"], best_params["f2"], best_params["f3"],
                            best_params["k"], best_params["dense"], best_params["drop"], best_params["lr"])
    final_model.fit(Xtr_cnn, y_train_bal, epochs=epochs_final, batch_size=best_params["batch"],
                    validation_split=0.1, verbose=1)

    # ----------------------------
    # Evaluation and Results
    # ----------------------------
    y_pred = final_model.predict(Xte_cnn).ravel()
    y_bin = (y_pred > 0.5).astype(int)
    auc_final = roc_auc_score(y_test, y_pred)

    st.subheader("Evaluation Metrics")
    st.write("**AUC:**", auc_final)
    st.write("**Confusion Matrix:**")
    st.write(confusion_matrix(y_test, y_bin))
    st.text("Classification Report:\n" + classification_report(y_test, y_bin, digits=4))

    # Fraud transactions table
    results_df = X_test.copy()
    results_df["Actual_Class"] = y_test
    results_df["Predicted_Class"] = y_bin
    fraud_df = results_df[results_df["Predicted_Class"] == 1]

    st.subheader("Detected Fraud Transactions")
    st.write(f"Total Fraud Predicted: {len(fraud_df)}")
    st.dataframe(fraud_df)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC={auc_final:.4f}")
    ax.plot([0, 1], [0, 1], "--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    st.pyplot(fig)

    elapsed = time.time() - start_total
    st.success(f"Completed in {elapsed/60:.2f} minutes.")
