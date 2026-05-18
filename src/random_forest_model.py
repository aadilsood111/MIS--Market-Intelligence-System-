from sklearn.ensemble import RandomForestRegressor


def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    """Train a Random Forest Regressor."""
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train.values.ravel())
    print(f"[random_forest] Trained with {n_estimators} trees.")
    return model
