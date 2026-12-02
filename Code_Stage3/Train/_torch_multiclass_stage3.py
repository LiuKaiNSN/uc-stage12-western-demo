# -*- coding: utf-8 -*-
"""
Stage3 三分类深度学习：通过 importlib 加载 XGBoost3 并替换分类器为 PyTorch（与 _deep_tabular_pipeline 轻量结构对齐）。
内层评估：固定超参 + 3 折 macro-F1（与二分类 deep 脚本的 FixedParams 内层评估一致，无 RandomizedSearchCV）。
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

_SCRIPT_DIR = Path(__file__).resolve().parent


def _load_xgb3_module():
    path = _SCRIPT_DIR / "XGBoost3.py"
    name = "_xgb3_stage3_internal"
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # 必须先注册到 sys.modules，否则 @dataclass 解析 cls.__module__ 时会得到 None（Python 3.10+）
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MLPClassifierMC(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, hidden_dim: int = 64, n_layers: int = 2, dropout: float = 0.2, activation: str = "gelu"):
        super().__init__()
        act_cls = nn.GELU if activation.lower() == "gelu" else nn.ReLU
        layers: List[nn.Module] = []
        in_dim = input_dim
        for _ in range(n_layers):
            layers.extend([nn.Linear(in_dim, hidden_dim), act_cls(), nn.Dropout(dropout)])
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class CrossLayer(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(input_dim) * 0.02)
        self.b = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        dot = torch.sum(xl * self.w[None, :], dim=1, keepdim=True)
        return xl + x0 * (dot + self.b[None, :])


class DCNV2ClassifierMC(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, num_cross_layers: int = 2, deep_layers: int = 1, deep_hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.cross_layers = nn.ModuleList([CrossLayer(input_dim) for _ in range(num_cross_layers)])
        deep: List[nn.Module] = []
        in_dim = input_dim
        for _ in range(deep_layers):
            deep.extend([nn.Linear(in_dim, deep_hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = deep_hidden_dim
        self.deep_tower = nn.Sequential(*deep)
        self.head = nn.Linear(input_dim + in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        xl = x
        for layer in self.cross_layers:
            xl = layer(x0, xl)
        xd = self.deep_tower(x)
        return self.head(torch.cat([xl, xd], dim=1))


class NumericTokenizer(nn.Module):
    def __init__(self, n_features: int, d_model: int, token_dropout: float):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.dropout = nn.Dropout(token_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        return self.dropout(tokens)


class FTTransformerClassifierMC(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        d_model: int = 32,
        n_blocks: int = 1,
        n_heads: int = 2,
        ffn_mult: float = 1.5,
        attn_dropout: float = 0.15,
        ff_dropout: float = 0.2,
        token_dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.tokenizer = NumericTokenizer(n_features=n_features, d_model=d_model, token_dropout=token_dropout)
        ff_dim = int(d_model * ffn_mult)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=attn_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_blocks)
        self.ff_dropout = nn.Dropout(ff_dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)
        enc = self.encoder(tokens)
        pooled = self.ff_dropout(enc.mean(dim=1))
        return self.head(pooled)


class TabTransformerClassifierMC(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        d_model: int = 32,
        n_blocks: int = 1,
        n_heads: int = 2,
        ffn_mult: float = 1.5,
        attn_dropout: float = 0.15,
        ff_dropout: float = 0.2,
        token_dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.value_proj = nn.Linear(1, d_model)
        self.column_embed = nn.Embedding(n_features, d_model)
        self.token_dropout = nn.Dropout(token_dropout)
        ff_dim = int(d_model * ffn_mult)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=attn_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_blocks)
        self.ff_dropout = nn.Dropout(ff_dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))
        self.register_buffer("col_idx", torch.arange(n_features, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x.unsqueeze(-1)
        tokens = self.value_proj(x1)
        col_emb = self.column_embed(self.col_idx)[None, :, :]
        tokens = self.token_dropout(tokens + col_emb)
        enc = self.encoder(tokens)
        pooled = self.ff_dropout(enc.mean(dim=1))
        return self.head(pooled)


def build_torch_model(model_name: str, input_dim: int, n_classes: int, model_params: Dict[str, Any]) -> nn.Module:
    name = model_name.lower()
    if name == "mlp":
        return MLPClassifierMC(input_dim=input_dim, n_classes=n_classes, **model_params)
    if name == "dcnv2":
        return DCNV2ClassifierMC(input_dim=input_dim, n_classes=n_classes, **model_params)
    if name == "fttransformer":
        return FTTransformerClassifierMC(n_features=input_dim, n_classes=n_classes, **model_params)
    if name == "tabtransformer":
        return TabTransformerClassifierMC(n_features=input_dim, n_classes=n_classes, **model_params)
    raise ValueError(f"Unsupported model_name: {model_name}")


def _loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _predict_proba_model(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(torch.from_numpy(x.astype(np.float32)), batch_size=batch_size, shuffle=False, drop_last=False)
    out: List[np.ndarray] = []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            logits = model(xb)
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
            out.append(prob)
    return np.concatenate(out, axis=0)


def _train_model(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    seed: int,
) -> Tuple[nn.Module, float]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tr_loader = _loader(x_tr, y_tr, batch_size, True)
    best_f1 = -1.0
    best_state = None
    bad = 0
    for _ in range(max_epochs):
        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        pva = _predict_proba_model(model, x_va, batch_size, device)
        vf1 = float(f1_score(y_va, np.argmax(pva, axis=1), average="macro", zero_division=0))
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1


class TorchMulticlassSklearnWrapper(BaseEstimator, ClassifierMixin):
    """Pipeline 末步：输入已为 IterativeImputer 后的 ndarray。"""

    def __init__(
        self,
        model_name: str,
        model_params: Dict[str, Any],
        batch_size: int,
        lr: float,
        weight_decay: float,
        max_epochs: int,
        early_stopping_patience: int,
        random_state: int,
    ):
        self.model_name = model_name
        self.model_params = dict(model_params)
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.random_state = random_state
        self.classes_: np.ndarray | None = None
        self.model_: nn.Module | None = None
        self.scaler_: StandardScaler | None = None
        self.n_features_in_: int | None = None

    def fit(self, X, y, **fit_params):
        del fit_params
        Xa = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(np.int64).ravel()
        self.classes_ = np.unique(y)
        self.n_features_in_ = Xa.shape[1]
        x_tr, x_va, y_tr, y_va = train_test_split(
            Xa, y, test_size=0.2, stratify=y, random_state=self.random_state
        )
        self.scaler_ = StandardScaler()
        x_tr = self.scaler_.fit_transform(x_tr).astype(np.float32)
        x_va = self.scaler_.transform(x_va).astype(np.float32)
        n_class = len(self.classes_)
        model = build_torch_model(self.model_name, x_tr.shape[1], n_class, self.model_params)
        self.model_, _ = _train_model(
            model,
            x_tr,
            y_tr,
            x_va,
            y_va,
            self.batch_size,
            self.lr,
            self.weight_decay,
            self.max_epochs,
            self.early_stopping_patience,
            self.random_state + 17,
        )
        return self

    def predict_proba(self, X):
        assert self.model_ is not None and self.scaler_ is not None
        Xa = self.scaler_.transform(np.asarray(X, dtype=float)).astype(np.float32)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_.to(device)
        return _predict_proba_model(self.model_, Xa, self.batch_size, device)


def _make_torch_pipeline(
    sx: Any,
    imputer: IterativeImputer,
    model_name: str,
    model_params: Dict[str, Any],
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    early_stopping_patience: int,
    random_state: int,
) -> Pipeline:
    torch_step = TorchMulticlassSklearnWrapper(
        model_name=model_name,
        model_params=model_params,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        early_stopping_patience=early_stopping_patience,
        random_state=random_state,
    )
    return Pipeline([("imputer", imputer), ("torch", torch_step)])


def _evaluate_torch_fixed_inner(
    sx: Any,
    X_train_sel: pd.DataFrame,
    y_train: np.ndarray,
    cfg: Any,
    class_names: List[str],
    random_state: int,
    model_name: str,
    model_params: Dict[str, Any],
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    early_stopping_patience: int,
) -> Tuple[dict, pd.DataFrame]:
    inner_cv = StratifiedKFold(n_splits=cfg.inner_folds, shuffle=True, random_state=random_state + 99)
    scores: List[float] = []
    for i, (tr_idx, va_idx) in enumerate(inner_cv.split(X_train_sel, y_train)):
        imp = sx.build_imputer(random_state=random_state + i * 11)
        pipe = _make_torch_pipeline(
            sx,
            imp,
            model_name,
            model_params,
            batch_size,
            lr,
            weight_decay,
            max_epochs,
            early_stopping_patience,
            random_state=random_state + i * 37,
        )
        pipe.fit(X_train_sel.iloc[tr_idx], y_train[tr_idx])
        proba = pipe.predict_proba(X_train_sel.iloc[va_idx])
        yp = np.argmax(proba, axis=1)
        scores.append(float(f1_score(y_train[va_idx], yp, average="macro", zero_division=0)))
    mean_f1 = float(np.mean(scores)) if scores else float("nan")
    std_f1 = float(np.std(scores)) if scores else float("nan")
    best_params = dict(model_params)
    best_params["best_inner_macro_f1"] = mean_f1
    for k, v in {
        "n_estimators": -1,
        "max_depth": -1,
        "learning_rate": -1.0,
        "subsample": -1.0,
        "colsample_bytree": -1.0,
        "reg_lambda": -1.0,
    }.items():
        if k not in best_params:
            best_params[k] = v
    row = {
        "split0_test_score": scores[0] if len(scores) > 0 else float("nan"),
        "split1_test_score": scores[1] if len(scores) > 1 else float("nan"),
        "split2_test_score": scores[2] if len(scores) > 2 else float("nan"),
        "mean_test_score": mean_f1,
        "std_test_score": std_f1,
        "rank_test_score": 1,
        "params": json.dumps(model_params, ensure_ascii=False),
    }
    return best_params, pd.DataFrame([row])


def _aggregate_torch_locked(model_params: Dict[str, Any], best_params_per_fold: pd.DataFrame) -> dict:
    out = dict(model_params)
    if "best_inner_macro_f1" in best_params_per_fold.columns:
        out["best_inner_macro_f1_median"] = float(best_params_per_fold["best_inner_macro_f1"].median())
    return out


def _build_xgb_named_pipeline(sx: Any, final_params: dict, random_state: int, num_class: int, **kwargs):
    del num_class
    return _make_torch_pipeline(
        sx,
        sx.build_imputer(random_state=random_state),
        kwargs["__torch_model_name"],
        kwargs["__torch_model_params"],
        kwargs["__batch_size"],
        kwargs["__lr"],
        kwargs["__weight_decay"],
        kwargs["__max_epochs"],
        kwargs["__early_stopping_patience"],
        random_state=random_state,
    )


def run_patched_main(
    *,
    model_display: str,
    model_name: str,
    model_params: Dict[str, Any],
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    early_stopping_patience: int,
) -> None:
    sx = _load_xgb3_module()
    torch_kw = {
        "__torch_model_name": model_name,
        "__torch_model_params": model_params,
        "__batch_size": batch_size,
        "__lr": lr,
        "__weight_decay": weight_decay,
        "__max_epochs": max_epochs,
        "__early_stopping_patience": early_stopping_patience,
    }

    def _build(final_params, random_state=0, num_class=3, **_kwargs):
        """与 XGBoost3.build_xgb_pipeline(final_params, random_state=..., num_class=...) 签名一致。"""
        return _build_xgb_named_pipeline(sx, final_params, random_state, num_class, **torch_kw)

    def _eval_inner(X_train_sel, y_train, cfg, class_names, random_state):
        return _evaluate_torch_fixed_inner(
            sx,
            X_train_sel,
            y_train,
            cfg,
            class_names,
            random_state,
            model_name,
            model_params,
            batch_size,
            lr,
            weight_decay,
            max_epochs,
            early_stopping_patience,
        )

    def _agg(df):
        return _aggregate_torch_locked(model_params, df)

    sx.build_xgb_pipeline = _build
    sx.evaluate_fixed_params_on_outer_train = _eval_inner
    sx.aggregate_locked_params = _agg

    orig_meta = sx.run_stage_a

    def _run_stage_a_wrapped(X_df, y, cfg, out_dir, class_names):
        orig_meta(X_df, y, cfg, out_dir, class_names=class_names)
        meta_path = out_dir / "stage_a_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["model"] = model_display
            meta["hyperparam_search"] = {
                "method": "FixedParams_inner_cv_macro_f1",
                "n_iter": 1,
                "model_params": model_params,
                "train_budget": {
                    "batch_size": batch_size,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "max_epochs": max_epochs,
                    "early_stopping_patience": early_stopping_patience,
                },
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    sx.run_stage_a = _run_stage_a_wrapped

    orig_b_meta = sx.run_stage_b

    def _run_stage_b_wrapped(X_df, y, cfg, out_dir, class_names):
        orig_b_meta(X_df, y, cfg, out_dir, class_names=class_names)
        fmp = out_dir / "final_model_meta.json"
        if fmp.exists():
            fm = json.loads(fmp.read_text(encoding="utf-8"))
            fm["model"] = model_display
            fmp.write_text(json.dumps(fm, ensure_ascii=False, indent=2), encoding="utf-8")

    sx.run_stage_b = _run_stage_b_wrapped

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if not sx.HAS_XGB:
        raise ImportError("XGBoost3 依赖 xgboost 用于 RFE，请先 pip install xgboost")

    print(f">>> Torch 三分类后端: {model_display} ({model_name})")
    sx.main()
