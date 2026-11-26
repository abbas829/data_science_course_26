import os

# 1. Patch part12_reusable_toolkit.py
path_p12 = os.path.join(os.path.dirname(__file__), "part12_reusable_toolkit.py")
with open(path_p12, "r", encoding="utf-8") as f:
    text_p12 = f.read()

target_p12 = """def generate_classification_dataset(
    n_samples: int = 2500,
    n_features: int = 10,
    n_informative: int = 6,
    imbalance_ratio: float = 0.20,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    '''Generates a reproducible imbalanced binary classification dataset.'''
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=2,
        weights=[1.0 - imbalance_ratio, imbalance_ratio],
        random_state=random_state
    )
    feature_names = [f"cls_feat_{i}" for i in range(n_features)]
    return X, y, feature_names"""

replacement_p12 = """def generate_classification_dataset(
    n_samples: int = 2500,
    n_features: int = 10,
    n_informative: int = 6,
    imbalance_ratio: float = 0.20,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    '''Generates a reproducible imbalanced binary classification dataset.'''
    n_inf = min(n_informative, max(2, n_features - 3))
    n_red = min(2, max(1, n_features - n_inf - 1))
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_inf,
        n_redundant=n_red,
        weights=[1.0 - imbalance_ratio, imbalance_ratio],
        random_state=random_state
    )
    feature_names = [f"cls_feat_{i}" for i in range(n_features)]
    return X, y, feature_names"""

# Handle both CRLF and LF
text_p12 = text_p12.replace("\r\n", "\n")
target_p12 = target_p12.replace("\r\n", "\n")
replacement_p12 = replacement_p12.replace("\r\n", "\n")

assert target_p12 in text_p12, "Target p12 not found"
text_p12 = text_p12.replace(target_p12, replacement_p12)
with open(path_p12, "w", encoding="utf-8") as f:
    f.write(text_p12)
print("Successfully patched part12_reusable_toolkit.py")

# 2. Patch part08_loss_comparison_and_hist_gb.py
path_p08 = os.path.join(os.path.dirname(__file__), "part08_loss_comparison_and_hist_gb.py")
with open(path_p08, "r", encoding="utf-8") as f:
    text_p08 = f.read()

text_p08 = text_p08.replace("\r\n", "\n")
text_p08 = text_p08.replace("n_large = 10000\np_large = 20", "n_large = 3500\np_large = 12")
text_p08 = text_p08.replace("n_large = 10,000", "n_large = 3,500")
text_p08 = text_p08.replace("N = 10,000", "N = 3,500")
text_p08 = text_p08.replace("n_estimators=100,\n    learning_rate=0.1,\n    max_depth=4,", "n_estimators=80,\n    learning_rate=0.1,\n    max_depth=3,")
text_p08 = text_p08.replace("max_iter=100,\n    learning_rate=0.1,\n    max_depth=4,", "max_iter=80,\n    learning_rate=0.1,\n    max_depth=3,")

with open(path_p08, "w", encoding="utf-8") as f:
    f.write(text_p08)
print("Successfully patched part08_loss_comparison_and_hist_gb.py")
