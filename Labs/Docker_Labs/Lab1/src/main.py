import json
import os

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "output")

if __name__ == "__main__":
    # Load the Breast Cancer dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    # Split the data (stratified so both classes appear in train and test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train a Gradient Boosting classifier
    model = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=3, random_state=42
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # Save the model and metrics
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(OUTPUT_DIR, "breast_cancer_model.pkl"))
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump({"accuracy": acc, "n_features": X.shape[1]}, f, indent=2)

    print(f"Saved model and metrics to {OUTPUT_DIR}/")
    print("The model training was successful")