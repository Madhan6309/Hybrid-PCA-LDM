from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

def create_classifier(model_name: str):
    if model_name == "Extra Trees":
        return ExtraTreesClassifier(
            n_estimators=250, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    return RandomForestClassifier(
        n_estimators=250, class_weight="balanced_subsample",
        random_state=42, n_jobs=-1
    )
