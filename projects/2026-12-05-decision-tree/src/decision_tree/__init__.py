"""decision-tree — a simple decision tree classifier using information gain splitting.

Supports depth limiting, minimum samples per split, and both predict and predict_proba
interfaces. Builds trees by recursively splitting on features that maximize information gain.
"""

from decision_tree.core import DecisionTreeClassifier

__all__ = ["DecisionTreeClassifier"]
__version__ = "0.1.0"
