# 基线接口与默认基线（T023-T025）
# contracts/baseline-interface.md：输入/输出约定；默认 One-Class SVM；支持注入

from abc import ABC, abstractmethod
from typing import Any

# 基线注册表：name -> (input 一致时产出预测/分数的可调用或实例)
_baseline_registry: dict[str, Any] = {}


class BaselineInterface(ABC):
    """基线接口：输入测试集特征/标签与留类设定，输出预测或异常分数。"""

    @abstractmethod
    def predict(self, X: Any, known_mask: Any | None = None) -> Any:
        """返回二分类预测或异常分数，与评估指标对齐。"""
        pass


def register_baseline(name: str, baseline: Any) -> None:
    """注入基线（T025）。"""
    _baseline_registry[name] = baseline


def get_baseline(name: str) -> Any | None:
    return _baseline_registry.get(name)


def list_baselines() -> list[str]:
    return list(_baseline_registry.keys())


class OneClassSVMBaseline(BaselineInterface):
    """默认基线：One-Class SVM（T024，research.md）。"""

    def __init__(self, **kwargs: Any) -> None:
        try:
            from sklearn.svm import OneClassSVM
            self._model = OneClassSVM(**kwargs)
        except ImportError:
            raise RuntimeError("scikit-learn required for OneClassSVMBaseline")

    def fit(self, X: Any) -> "OneClassSVMBaseline":
        self._model.fit(X)
        return self

    def predict(self, X: Any, known_mask: Any | None = None) -> Any:
        # 返回 1 (inlier) / -1 (outlier)，与开放集 known/unknown 对齐
        return self._model.predict(X)


# 开箱可用：注册默认基线
def _default_baseline() -> OneClassSVMBaseline:
    return OneClassSVMBaseline(kernel="rbf", gamma="auto")


_baseline_registry["one_class_svm"] = _default_baseline
