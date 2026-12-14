"""Task classification engine with rule-based, scikit-learn, and optional embedding classifiers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from promptroute.exceptions import ConfigurationError, OptionalDependencyError
from promptroute.types import TaskCategory, TaskClassificationResult

# Ordered pattern groups for deterministic Stage-1 classification.
_RULE_PATTERNS: list[tuple[TaskCategory, list[str], float]] = [
    (
        TaskCategory.STRUCTURED_JSON,
        [
            r"\bjson\b",
            r"\bjson\s+object\b",
            r"\bvalid\s+json\b",
            r"\bschema\b",
            r"\breturn\s+only\s+json\b",
            r"\boutput\s+as\s+json\b",
        ],
        1.3,
    ),
    (
        TaskCategory.CODE_EXPLANATION,
        [
            r"\bexplain\s+(?:what\s+)?(?:this|the\s+following)?\s*(?:code|function|snippet|script|class|algorithm)\b",
            r"\bwhat\s+does\s+(?:this|the)\s+(?:code|function|script)\s+do\b",
            r"\bwalk\s+through\s+(?:this|the)\s+code\b",
            r"\btime\s+complexity\s+of\s+(?:this|the)\s+(?:code|function)\b",
        ],
        1.35,
    ),
    (
        TaskCategory.CODE_GENERATION,
        [
            r"\bwrite\s+(?:a\s+)?(?:python|javascript|typescript|sql|bash|rust|go|c\+\+|java)?\s*(?:function|script|program|class|query|method|code)\b",
            r"\bimplement\s+(?:a\s+)?(?:function|class|algorithm|method|parser)\b",
            r"\bgenerate\s+(?:python|sql|code)\b",
            r"\bdef\s+\w+\(",
            r"\bcreate\s+a\s+(?:python|sql|regex)\b",
        ],
        1.25,
    ),
    (
        TaskCategory.TRANSLATION,
        [
            r"\btranslate\b",
            r"\bin\s+(?:french|spanish|german|turkish|italian|japanese|portuguese|arabic)\b",
            r"\bfrom\s+\w+\s+to\s+(?:english|french|spanish|german|turkish)\b",
        ],
        1.3,
    ),
    (
        TaskCategory.SUMMARIZATION,
        [
            r"\bsummarize\b",
            r"\bsummary\b",
            r"\btl;?dr\b",
            r"\bcondense\b",
            r"\bkey\s+takeaways\b",
            r"\bin\s+(?:one|two|three|\d+)\s+(?:sentence|bullet|line)s?\b",
        ],
        1.25,
    ),
    (
        TaskCategory.TEXT_CLASSIFICATION,
        [
            r"\bclassify\b",
            r"\bsentiment\b",
            r"\bpositive\b.*\bnegative\b",
            r"\bcategorize\b",
            r"\bspam\s+or\s+ham\b",
            r"\blabel\s+(?:this|the)\s+(?:text|review|message|email)\b",
        ],
        1.25,
    ),
    (
        TaskCategory.INFORMATION_EXTRACTION,
        [
            r"\bextract\b",
            r"\bnamed\s+entit(?:y|ies)\b",
            r"\blist\s+all\s+(?:dates|names|emails|organizations|entities|keywords)\b",
            r"\bfind\s+the\s+(?:email|phone|date|price|company|author)\b",
            r"\bpull\s+out\b",
        ],
        1.2,
    ),
    (
        TaskCategory.MATHEMATICAL_REASONING,
        [
            r"\bsolve\b.*\b(?:\d+|equation|algebra|probability|percent|area|perimeter|average|mean|ratio)\b",
            r"\bcalculate\b",
            r"\bcompute\b",
            r"\bhow\s+many\b.*\b(?:total|remain|left|each|cost|hours|miles|km)\b",
            r"\b\d+\s*[\+\-\*/\^]\s*\d+\b",
            r"\bpercentage\b",
            r"\bderivative\b|\bintegral\b|\bfactorial\b",
        ],
        1.2,
    ),
    (
        TaskCategory.LOGICAL_REASONING,
        [
            r"\bif\s+.+\s+then\b",
            r"\ball\s+\w+\s+are\s+\w+\b",
            r"\bsyllogism\b|\bdeduce\b|\binfer\b|\blogically\b",
            r"\btruth\s+value\b|\bmust\s+be\s+true\b|\bcannot\s+be\s+true\b",
            r"\bpuzzle\b|\bordering\b|\bwhich\s+statement\s+follows\b",
        ],
        1.2,
    ),
    (
        TaskCategory.CREATIVE_WRITING,
        [
            r"\bwrite\s+a\s+(?:short\s+)?(?:story|poem|haiku|dialogue|essay|tagline|slogan)\b",
            r"\bcompose\s+a\s+(?:poem|story|letter)\b",
            r"\bcreative\b|\bfiction\b|\bmetaphor\b",
        ],
        1.2,
    ),
    (
        TaskCategory.GENERAL_QA,
        [
            r"^(?:what|who|when|where|why|which|how)\b",
            r"\bdefine\b|\bcapital\s+of\b|\bmeaning\s+of\b",
            r"\banswer\s+the\s+question\b|\bfact\b",
            r"\?\s*$",
        ],
        0.95,
    ),
]


class RuleBasedTaskClassifier:
    """Deterministic Stage-1 rule-based task classifier."""

    name = "rule_based"

    def __init__(self) -> None:
        self._compiled: list[tuple[TaskCategory, list[re.Pattern[str]], float]] = [
            (cat, [re.compile(p, re.IGNORECASE | re.DOTALL) for p in patterns], weight)
            for cat, patterns, weight in _RULE_PATTERNS
        ]

    def classify(self, prompt: str) -> TaskClassificationResult:
        """Classify a prompt using regex and keyword heuristics."""
        scores: dict[str, float] = {}
        matched_signals: list[str] = []

        for category, patterns, weight in self._compiled:
            hits = 0
            for pat in patterns:
                if pat.search(prompt):
                    hits += 1
                    matched_signals.append(f"{category.value}:{pat.pattern}")
            if hits > 0:
                scores[category.value] = round(min(1.0, 0.45 + 0.22 * hits) * weight, 4)

        if not scores:
            return TaskClassificationResult(
                category=TaskCategory.UNKNOWN,
                confidence=0.35,
                classifier_name=self.name,
                scores={TaskCategory.UNKNOWN.value: 0.35},
                matched_signals=[],
            )

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_label, best_score = ranked[0]
        total = sum(scores.values()) or 1.0
        norm_scores = {k: round(v / total, 4) for k, v in scores.items()}
        conf = round(min(0.98, max(0.40, best_score / max(1.0, total * 0.75))), 4)

        return TaskClassificationResult(
            category=TaskCategory(best_label),
            confidence=conf,
            classifier_name=self.name,
            scores=norm_scores,
            matched_signals=matched_signals[:10],
        )


SklearnAlgorithm = Literal["logistic_regression", "linear_svm", "naive_bayes"]


class SklearnTaskClassifier:
    """Lightweight Stage-2 Scikit-learn TF-IDF task classifier with JSON serialization."""

    def __init__(self, algorithm: SklearnAlgorithm = "logistic_regression") -> None:
        self.algorithm = algorithm
        self.name = f"sklearn_{algorithm}"
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,
            sublinear_tf=True,
            lowercase=True,
        )
        self._model: Any = None
        self._classes: list[str] = []
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, texts: list[str], labels: list[TaskCategory | str]) -> SklearnTaskClassifier:
        """Fit TF-IDF and linear/NB classifier on labeled training prompts."""
        if len(texts) != len(labels) or len(texts) < 4:
            raise ConfigurationError("Training texts and labels must have equal length >= 4.")
        y = [lbl.value if isinstance(lbl, TaskCategory) else str(lbl) for lbl in labels]
        x_mat = self._vectorizer.fit_transform(texts)

        if self.algorithm == "logistic_regression":
            clf: Any = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
        elif self.algorithm == "linear_svm":
            base_svm = LinearSVC(C=1.0, random_state=42)
            # Use 2-fold calibration only if enough samples per class, else raw LinearSVC
            min_count = min(y.count(c) for c in set(y))
            if min_count >= 2:
                clf = CalibratedClassifierCV(base_svm, cv=min(3, min_count))
            else:
                clf = base_svm
        elif self.algorithm == "naive_bayes":
            clf = MultinomialNB(alpha=0.5)
        else:
            raise ConfigurationError(f"Unsupported algorithm: {self.algorithm}")

        clf.fit(x_mat, y)
        self._model = clf
        self._classes = [str(c) for c in clf.classes_]
        self._is_fitted = True
        return self

    def classify(self, prompt: str) -> TaskClassificationResult:
        """Predict task category for a single prompt."""
        if not self._is_fitted or self._model is None:
            raise ConfigurationError("SklearnTaskClassifier must be fitted before calling classify().")
        x_vec = self._vectorizer.transform([prompt])
        pred = str(self._model.predict(x_vec)[0])
        scores: dict[str, float] = {}
        if hasattr(self._model, "predict_proba"):
            probs = self._model.predict_proba(x_vec)[0]
            scores = {cls: round(float(p), 4) for cls, p in zip(self._classes, probs, strict=True)}
            conf = float(max(probs))
        elif hasattr(self._model, "decision_function"):
            margins = np.asarray(self._model.decision_function(x_vec))[0]
            exps = np.exp(margins - np.max(margins))
            probs = exps / np.sum(exps)
            scores = {cls: round(float(p), 4) for cls, p in zip(self._classes, probs, strict=True)}
            conf = float(np.max(probs))
        else:
            conf = 0.6
            scores = {pred: conf}

        return TaskClassificationResult(
            category=TaskCategory(pred),
            confidence=round(min(1.0, max(0.0, conf)), 4),
            classifier_name=self.name,
            scores=scores,
        )

    def evaluate(
        self, texts: list[str], labels: list[TaskCategory | str]
    ) -> dict[str, Any]:
        """Evaluate accuracy and macro F1 on a held-out evaluation split."""
        if not self._is_fitted:
            raise ConfigurationError("Classifier must be fitted before evaluation.")
        y_true = [lbl.value if isinstance(lbl, TaskCategory) else str(lbl) for lbl in labels]
        y_pred = [self.classify(t).category.value for t in texts]
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "sample_count": len(y_true),
            "predictions": y_pred,
        }

    def save_json(self, path: str | Path) -> Path:
        """Persist a fitted LogisticRegression or MultinomialNB classifier safely in JSON (no pickle)."""
        if not self._is_fitted or self._model is None:
            raise ConfigurationError("Cannot save an unfitted classifier.")
        if self.algorithm == "linear_svm":
            raise ConfigurationError(
                "JSON serialization supports 'logistic_regression' and 'naive_bayes' directly."
            )
        vocab = {k: int(v) for k, v in self._vectorizer.vocabulary_.items()}
        idf = [float(x) for x in self._vectorizer.idf_]
        payload: dict[str, Any] = {
            "format": "promptroute-sklearn-classifier-v1",
            "algorithm": self.algorithm,
            "classes": self._classes,
            "vocabulary": vocab,
            "idf": idf,
            "ngram_range": list(self._vectorizer.ngram_range),
        }
        if self.algorithm == "logistic_regression":
            payload["coef"] = self._model.coef_.tolist()
            payload["intercept"] = self._model.intercept_.tolist()
        else:
            payload["feature_log_prob"] = self._model.feature_log_prob_.tolist()
            payload["class_log_prior"] = self._model.class_log_prior_.tolist()

        out = Path(path)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> SklearnTaskClassifier:
        """Load a JSON-serialized classifier without pickle execution."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("format") != "promptroute-sklearn-classifier-v1":
            raise ConfigurationError("Invalid classifier JSON format header.")
        algo: SklearnAlgorithm = raw["algorithm"]
        obj = cls(algorithm=algo)
        vec = TfidfVectorizer(
            ngram_range=tuple(raw["ngram_range"]),
            sublinear_tf=True,
            lowercase=True,
            vocabulary=raw["vocabulary"],
        )
        vec.idf_ = np.asarray(raw["idf"], dtype=np.float64)
        obj._vectorizer = vec
        obj._classes = list(raw["classes"])

        if algo == "logistic_regression":
            model = LogisticRegression()
            model.classes_ = np.asarray(obj._classes)
            model.coef_ = np.asarray(raw["coef"], dtype=np.float64)
            model.intercept_ = np.asarray(raw["intercept"], dtype=np.float64)
            obj._model = model
        elif algo == "naive_bayes":
            model_nb = MultinomialNB()
            model_nb.classes_ = np.asarray(obj._classes)
            model_nb.feature_log_prob_ = np.asarray(raw["feature_log_prob"], dtype=np.float64)
            model_nb.class_log_prior_ = np.asarray(raw["class_log_prior"], dtype=np.float64)
            obj._model = model_nb
        else:
            raise ConfigurationError(f"Unsupported serialized algorithm: {algo}")

        obj._is_fitted = True
        return obj


class EmbeddingTaskClassifier:
    """Optional Stage-3 prototype embedding classifier using ``sentence-transformers``."""

    name = "embedding_prototype"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._encoder: Any = None
        self._centroids: dict[str, np.ndarray] = {}

    def _ensure_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise OptionalDependencyError(
                "EmbeddingTaskClassifier requires optional dependency. "
                "Install with: pip install 'promptroute[embeddings]'"
            ) from exc
        self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def fit(self, texts: list[str], labels: list[TaskCategory | str]) -> EmbeddingTaskClassifier:
        encoder = self._ensure_encoder()
        embs = encoder.encode(texts, normalize_embeddings=True)
        grouped: dict[str, list[np.ndarray]] = {}
        for emb, lbl in zip(embs, labels, strict=True):
            key = lbl.value if isinstance(lbl, TaskCategory) else str(lbl)
            grouped.setdefault(key, []).append(np.asarray(emb, dtype=np.float64))
        self._centroids = {}
        for key, vecs in grouped.items():
            mean_vec = np.mean(vecs, axis=0)
            norm = np.linalg.norm(mean_vec) or 1.0
            self._centroids[key] = mean_vec / norm
        return self

    def classify(self, prompt: str) -> TaskClassificationResult:
        if not self._centroids:
            raise ConfigurationError("EmbeddingTaskClassifier must be fitted before classify().")
        encoder = self._ensure_encoder()
        vec = np.asarray(encoder.encode([prompt], normalize_embeddings=True)[0], dtype=np.float64)
        sims = {k: float(np.dot(vec, c)) for k, c in self._centroids.items()}
        best_k = max(sims, key=lambda k: sims[k])
        exps = np.exp(np.array(list(sims.values())) * 5.0)
        probs = exps / np.sum(exps)
        norm_scores = {k: round(float(p), 4) for k, p in zip(sims.keys(), probs, strict=True)}
        return TaskClassificationResult(
            category=TaskCategory(best_k),
            confidence=norm_scores[best_k],
            classifier_name=self.name,
            scores=norm_scores,
        )


class HybridTaskClassifier:
    """Combines Stage-1 rule-based classification with Stage-2 ML classification."""

    name = "hybrid_classifier"

    def __init__(
        self,
        rule_classifier: RuleBasedTaskClassifier | None = None,
        ml_classifier: SklearnTaskClassifier | None = None,
    ) -> None:
        self.rule_classifier = rule_classifier or RuleBasedTaskClassifier()
        self.ml_classifier = ml_classifier

    def classify(self, prompt: str) -> TaskClassificationResult:
        rule_res = self.rule_classifier.classify(prompt)
        if self.ml_classifier is None or not self.ml_classifier.is_fitted:
            return rule_res

        ml_res = self.ml_classifier.classify(prompt)
        if rule_res.category == ml_res.category:
            combined_conf = min(0.99, 0.5 * rule_res.confidence + 0.5 * ml_res.confidence + 0.1)
            return TaskClassificationResult(
                category=rule_res.category,
                confidence=round(combined_conf, 4),
                classifier_name=self.name,
                scores=ml_res.scores or rule_res.scores,
                matched_signals=rule_res.matched_signals,
            )

        if rule_res.category == TaskCategory.UNKNOWN:
            return ml_res
        if rule_res.confidence >= 0.78 and rule_res.matched_signals:
            return rule_res
        if ml_res.confidence > rule_res.confidence + 0.12:
            return ml_res
        return rule_res
