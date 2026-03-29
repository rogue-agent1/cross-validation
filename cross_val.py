#!/usr/bin/env python3
"""Cross-validation — k-fold, stratified, and leave-one-out."""
import random, math, sys
from collections import Counter

def k_fold_split(n, k=5):
    indices = list(range(n)); random.shuffle(indices)
    fold_size = n // k; folds = []
    for i in range(k):
        start = i * fold_size; end = start + fold_size if i < k-1 else n
        test = set(indices[start:end]); train = [j for j in indices if j not in test]
        folds.append((train, list(test)))
    return folds

def stratified_k_fold(y, k=5):
    by_class = {}
    for i, label in enumerate(y): by_class.setdefault(label, []).append(i)
    for cls in by_class: random.shuffle(by_class[cls])
    folds = [([],[]) for _ in range(k)]
    for cls, indices in by_class.items():
        fold_size = len(indices) // k
        for f in range(k):
            start = f * fold_size; end = start + fold_size if f < k-1 else len(indices)
            test_idx = set(indices[start:end])
            folds[f][1].extend(indices[start:end])
            folds[f][0].extend(i for i in indices if i not in test_idx)
    return [(train, test) for train, test in folds]

class MajorityClassifier:
    def fit(self, X, y): self.majority = Counter(y).most_common(1)[0][0]
    def predict(self, X): return [self.majority]*len(X)
    def accuracy(self, X, y): preds = self.predict(X); return sum(p==yi for p,yi in zip(preds,y))/len(y)

def cross_validate(model_cls, X, y, k=5):
    folds = stratified_k_fold(y, k); scores = []
    for train_idx, test_idx in folds:
        model = model_cls()
        Xt = [X[i] for i in train_idx]; yt = [y[i] for i in train_idx]
        Xv = [X[i] for i in test_idx]; yv = [y[i] for i in test_idx]
        model.fit(Xt, yt); scores.append(model.accuracy(Xv, yv))
    return scores

if __name__ == "__main__":
    random.seed(42); X, y = [], []
    for _ in range(100):
        x = [random.gauss(0,1), random.gauss(0,1)]; X.append(x)
        y.append("A" if sum(x) > 0 else "B")
    scores = cross_validate(MajorityClassifier, X, y, k=5)
    mean = sum(scores)/len(scores); std = math.sqrt(sum((s-mean)**2 for s in scores)/len(scores))
    print(f"5-Fold CV (Majority baseline):")
    print(f"  Scores: {[f'{s:.3f}' for s in scores]}")
    print(f"  Mean: {mean:.3f} ± {std:.3f}")
