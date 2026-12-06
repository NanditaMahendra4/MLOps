import logging
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

logging.basicConfig(
    filename="training.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

try:
    data = load_digits()
    X, y = data.data, data.target
    logging.info(
        f"Dataset: digits, samples={X.shape[0]}, features={X.shape[1]}, "
        f"classes={len(data.target_names)}"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logging.info(f"Number of training samples: {len(X_train)}")
    logging.info(f"Number of testing samples: {len(X_test)}")

    for n_trees in [10, 50, 100, 200]:
        run = f"[run n_estimators={n_trees}]"
        logging.info(f"{run} Starting model training...")

        model = RandomForestClassifier(n_estimators=n_trees, random_state=42)
        start = time.time()
        model.fit(X_train, y_train)
        duration = time.time() - start
        logging.info(f"{run} Model training completed in {duration:.2f} seconds")

        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average="weighted")
        logging.info(f"{run} Model accuracy on test data: {acc:.4f}")
        logging.info(f"{run} F1 Score: {f1:.4f}")

        cm = confusion_matrix(y_test, predictions)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        tn = cm.sum() - (tp + fp + fn)
        fp_rate = np.mean(fp / (fp + tn))
        fn_rate = np.mean(fn / (fn + tp))
        logging.info(f"{run} Macro False Positive Rate: {fp_rate:.4f}")
        logging.info(f"{run} Macro False Negative Rate: {fn_rate:.4f}")

        for digit in range(len(tp)):
            recall = tp[digit] / (tp[digit] + fn[digit])
            if recall < 0.95:
                logging.warning(f"{run} Low recall for digit {digit}: {recall:.3f}")

        top = np.argsort(model.feature_importances_)[::-1][:5]
        top_str = ", ".join(
            f"pixel_{i}={model.feature_importances_[i]:.4f}" for i in top
        )
        logging.info(f"{run} Top 5 feature importances: {top_str}")

    logging.info("All training runs finished")

except Exception as e:
    logging.error(f"Training failed: {e}")
    raise