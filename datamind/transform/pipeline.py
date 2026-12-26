"""AST-validated calculated columns and tabular transformations."""

from __future__ import annotations

import ast
import operator
from typing import Any, Literal

import numpy as np
import pandas as pd

from datamind.core.security import validate_safe_expression

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_SAFE_FUNCS = {
    "abs": np.abs,
    "round": np.round,
    "min": np.minimum,
    "max": np.maximum,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "exp": np.exp,
}


def _eval_ast_node(node: ast.AST, df: pd.DataFrame) -> Any:
    """Recursively evaluate a validated AST node over DataFrame columns."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, df)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return df[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast_node(node.operand, df)
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.Not):
            return ~val
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, df)
        right = _eval_ast_node(node.right, df)
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Compare):
        left = _eval_ast_node(node.left, df)
        res = True
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_ast_node(comp, df)
            res = res & _CMP_OPS[type(op)](left, right)
            left = right
        return res
    if isinstance(node, ast.BoolOp):
        vals = [_eval_ast_node(v, df) for v in node.values]
        acc = vals[0]
        for v in vals[1:]:
            acc = (acc & v) if isinstance(node.op, ast.And) else (acc | v)
        return acc
    if isinstance(node, ast.IfExp):
        cond = _eval_ast_node(node.test, df)
        t_val = _eval_ast_node(node.body, df)
        f_val = _eval_ast_node(node.orelse, df)
        return np.where(cond, t_val, f_val)
    if isinstance(node, ast.Call):
        fn_name = node.func.id  # validated in validate_safe_expression
        args = [_eval_ast_node(a, df) for a in node.args]
        return _SAFE_FUNCS[fn_name](*args)
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def add_calculated_column(df: pd.DataFrame, new_col: str, expression: str) -> pd.DataFrame:
    """Safely compute and add a new column using an AST-validated formula."""
    if not new_col or not new_col.strip():
        raise ValueError("New column name is required.")
    tree = validate_safe_expression(expression, df.columns)
    out = df.copy()
    out[new_col.strip()] = _eval_ast_node(tree, out)
    return out


def join_datasets(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_on: str,
    right_on: str,
    how: Literal["inner", "left", "right", "outer"] = "inner",
) -> pd.DataFrame:
    """Join two DataFrames with clear suffixes."""
    return pd.merge(left_df, right_df, left_on=left_on, right_on=right_on, how=how, suffixes=("_left", "_right"))


def append_datasets(top_df: pd.DataFrame, bottom_df: pd.DataFrame) -> pd.DataFrame:
    """Stack two DataFrames vertically."""
    return pd.concat([top_df, bottom_df], ignore_index=True)


def pivot_dataset(
    df: pd.DataFrame,
    index_col: str,
    columns_col: str,
    values_col: str,
    aggfunc: Literal["sum", "mean", "count", "median"] = "sum",
) -> pd.DataFrame:
    """Create a pivot table flattened to a standard DataFrame."""
    pt = pd.pivot_table(df, index=index_col, columns=columns_col, values=values_col, aggfunc=aggfunc, fill_value=0)
    pt.columns = [str(c) for c in pt.columns]
    return pt.reset_index()


def unpivot_dataset(
    df: pd.DataFrame,
    id_vars: list[str],
    value_vars: list[str],
    var_name: str = "Variable",
    value_name: str = "Value",
) -> pd.DataFrame:
    """Unpivot (melt) wide columns into long format."""
    return pd.melt(df, id_vars=id_vars, value_vars=value_vars, var_name=var_name, value_name=value_name)
