import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import joblib


def train_model(csv_path, model_output_path):
    df = pd.read_csv(csv_path)
    print("Columns in CSV:", df.columns.tolist())

    # Drop id column (not a feature)
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Handle missing BMI with median
    if "bmi" in df.columns:
        df["bmi"] = df["bmi"].fillna(df["bmi"].median())

    target_col = "stroke"
    if target_col not in df.columns:
        raise ValueError("Target column 'stroke' not found in CSV.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    print("Numeric features:", numeric_features)
    print("Categorical features:", categorical_features)

    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    model = MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", max_iter=500, random_state=42)

    clf = Pipeline(steps=[("preprocessor", preprocessor),
                         ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))

    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    joblib.dump(clf, model_output_path)
    print("Model saved to %s" % model_output_path)


if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    csv_path = os.path.join(base_dir, "healthcare-dataset-stroke-data.csv")
    model_output_path = os.path.join(base_dir, "models", "stroke_model.pkl")
    train_model(csv_path, model_output_path)
