import os
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def train_and_save():
    os.makedirs("models", exist_ok=True)

    # Load dataset
    iris = load_iris()
    X, y = iris.data, iris.target

    # Train model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)

    # Persist model
    model_path = os.path.join("models", "model.joblib")
    joblib.dump(clf, model_path)
    print(f"Model saved successfully to {model_path}")


if __name__ == "__main__":
    train_and_save()