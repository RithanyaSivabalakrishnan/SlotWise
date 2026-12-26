"""
Conditional logit (McFadden): the standard model for choosing one option from a set.

Each slot gets a score, utility = features x coefficients. The chance of a slot
being chosen is exp(utility) divided by the sum of exp(utility) over all slots
offered in the same order (softmax). Unlike ordinary logistic regression, it
learns from the whole order at once instead of treating slots as unrelated rows.
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin


class ConditionalLogit(ClassifierMixin, BaseEstimator):
    """scikit-learn style classifier. Every order must offer the same number of slots."""

    def __init__(self, l2: float = 1e-4):
        self.l2 = l2

    def fit(self, X, y, groups):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        order = np.argsort(np.asarray(groups), kind="stable")
        _, sizes = np.unique(np.asarray(groups), return_counts=True)
        if len(set(sizes)) != 1:
            raise ValueError("Every order must have the same number of slots.")

        n_slots = int(sizes[0])
        X_sets = X[order].reshape(-1, n_slots, X.shape[1])
        y_sets = y[order].reshape(-1, n_slots)
        if not (y_sets.sum(axis=1) == 1).all():
            raise ValueError("Every order must have exactly one chosen slot.")

        def loss_and_gradient(coef):
            utility = X_sets @ coef
            utility = utility - utility.max(axis=1, keepdims=True)
            share = np.exp(utility)
            share /= share.sum(axis=1, keepdims=True)
            loss = -np.log((share * y_sets).sum(axis=1)).mean() + self.l2 * coef @ coef
            gradient = np.einsum("os,osf->f", share - y_sets, X_sets) / len(X_sets)
            return loss, gradient + 2 * self.l2 * coef

        result = minimize(loss_and_gradient, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
        self.coef_ = result.x
        self.n_slots_ = n_slots
        self.classes_ = np.array([0, 1])
        return self

    def choice_weights(self, X):
        """exp(utility). Divide by the total within an order to get probabilities."""
        return np.exp(np.asarray(X, dtype=float) @ self.coef_)

    def predict_proba(self, X):
        """
        Probability for a slot on its own, assuming its rivals are average slots
        (utility 0, because features are standardised). Approximate: use
        choice_weights with the full order whenever the rivals are known.
        """
        weight = self.choice_weights(X)
        chosen = weight / (weight + self.n_slots_ - 1)
        return np.column_stack([1 - chosen, chosen])
