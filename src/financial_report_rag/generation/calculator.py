"""Deterministic arithmetic on two quoted financial operands."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
import re
import unicodedata


_UNSIGNED_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_NUMBER = rf"[+-]?{_UNSIGNED_NUMBER}"
NUMBER_TOKEN = re.compile(rf"(?<![0-9.,+-]){_NUMBER}(?![0-9]|[.,][0-9])")
_SCALES = {"": 0, "千": 3, "万": 4, "百万": 6, "亿": 8}
_CURRENCIES = {"人民币": "CNY", "港元": "HKD", "港币": "HKD", "美元": "USD",
               "CNY": "CNY", "RMB": "CNY", "HKD": "HKD", "USD": "USD"}
_CURRENCY_NAMES = {"CNY": "人民币", "HKD": "港元", "USD": "美元"}
_OPS = {"add", "subtract", "multiply", "divide", "ratio_percent", "yoy_growth", "pp_diff"}
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)


def normalized_numeric_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("−", "-")


def parse_decimal(value: str) -> Decimal:
    if not isinstance(value, str):
        raise ValueError("操作数的数值须为原文字符串")
    text = normalized_numeric_text(value).strip()
    if len(text) > 100:
        raise ValueError("数值格式无效")
    if text.startswith("(") and text.endswith(")") and re.fullmatch(_UNSIGNED_NUMBER, text[1:-1]):
        text = "-" + text[1:-1]
    if not re.fullmatch(_NUMBER, text):
        raise ValueError("数值格式无效")
    return Decimal(text.replace(",", ""))


@dataclass(frozen=True)
class Unit:
    text: str
    dimension: str
    scale: int = 0
    currency: str = ""


def _read_unit(value: str) -> Unit:
    text = "".join(unicodedata.normalize("NFKC", value).split())
    if not text:
        return Unit("", "scalar")
    if text == "%":
        return Unit(text, "percent")
    if text == "个百分点":
        return Unit(text, "percentage_point")
    if text in {"人", "名"}:
        return Unit(text, "people")
    # Separate currency from scale, supporting prefixes and suffixes such as
    # 人民币千元, 亿元人民币, 万港元, and USD 百万元.
    for name, code in _CURRENCIES.items():
        if text.upper().startswith(name):
            rest = text[len(name):].removesuffix("元")
        elif text.upper().endswith(name):
            rest = text[:-len(name)].removesuffix("元")
        else:
            continue
        if rest in _SCALES:
            return Unit(text, "money", _SCALES[rest], code)
    if text.endswith("元") and text[:-1] in _SCALES:
        return Unit(text, "money", _SCALES[text[:-1]])
    return Unit(text, text)


def _decimal_text(value: Decimal, decimals: int | None = None) -> str:
    if decimals is not None:
        value = value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    if value.is_zero():
        value = abs(value)
    text = format(value, "f")
    return text if decimals is not None or "." not in text else text.rstrip("0").rstrip(".")


def _visible_scope(value: str) -> str:
    scope = "".join(value.split()).removesuffix("口径").removesuffix("财务报表").removesuffix("报表")
    return "" if scope in {"", "未注明", "未知", "未披露"} else scope


def _compatible(a: Unit, b: Unit, a_ref, b_ref) -> str:
    if a.dimension != b.dimension:
        raise ValueError(f"单位量纲不兼容（{a.text or '无单位'}、{b.text or '无单位'}）")
    if a.currency and b.currency and a.currency != b.currency:
        raise ValueError(f"币种不一致（{a.text}、{b.text}）")
    currency = a.currency or b.currency
    if currency in {"HKD", "USD"} and bool(a.currency) != bool(b.currency) and (a_ref is None or a_ref != b_ref):
        raise ValueError("币种无法对齐：跨引用的一侧金额仅标元")
    if a.dimension == "money" and currency and not a.currency:
        if currency == "CNY":
            return _CURRENCY_NAMES[currency] + a.text
        return a.text.removesuffix("元") + _CURRENCY_NAMES[currency]
    return a.text


def _as_decimal(value: Decimal, given: str, own_unit: Unit, output_unit: str) -> str:
    text = given.strip() + own_unit.text
    if own_unit.text != output_unit:
        text += f"（= {_decimal_text(value)}{output_unit}）"
    return text


def _ordered_operands(op: str, operands: list[dict]) -> tuple[dict, dict]:
    roles = tuple(item.get("role") for item in operands)
    if op == "yoy_growth":
        expected = ("current", "prior")
    elif op in {"divide", "ratio_percent"} and set(roles) == {"numerator", "denominator"}:
        expected = ("numerator", "denominator")
    elif op in {"subtract", "pp_diff"} and set(roles) == {"current", "prior"}:
        expected = ("current", "prior")
    else:
        expected = ("left", "right")
    if roles == expected[::-1]:
        return operands[1], operands[0]
    if roles == expected or roles == (None, None) and op != "yoy_growth":
        return operands[0], operands[1]
    raise ValueError("操作数角色缺失或互相冲突")


def relative_percent(current: Decimal, prior: Decimal) -> Decimal:
    if prior <= _ZERO:
        raise ValueError("同比基数必须大于 0")
    return (current - prior) / prior * _HUNDRED


def ratio_percent(numerator: Decimal, denominator: Decimal) -> Decimal:
    return numerator / denominator * _HUNDRED


def _calculate(op: str, operands: list[dict], allow_scope_comparison: bool) -> tuple[Decimal, str, str]:
    # A direct calculator call may use ordered values for ordinary binary ops.
    # The JSON protocol supplies roles so nonsymmetric operations can be ordered.
    if op == "yoy_growth" and all("role" not in item for item in operands):
        first, second = operands
    else:
        first, second = _ordered_operands(op, operands)
    a, b = (parse_decimal(item.get("value")) for item in (first, second))
    a_unit, b_unit = (_read_unit(item.get("unit") or "") for item in (first, second))
    scopes = [_visible_scope(item.get("scope") or "") for item in (first, second)]
    if all(scopes) and scopes[0] != scopes[1]:
        comparing = (allow_scope_comparison and set(scopes) == {"合并", "母公司"}
                     and op in {"subtract", "ratio_percent", "divide", "pp_diff"})
        if not comparing:
            raise ValueError(f"报告口径不一致（{scopes[0]}、{scopes[1]}）")
    left = first["value"].strip() + a_unit.text
    right = second["value"].strip() + b_unit.text
    if op == "multiply":
        scalar = {"scalar", "percent"}
        if a_unit.dimension in scalar and b_unit.dimension not in scalar:
            a, b, a_unit, b_unit, left, right = b, a, b_unit, a_unit, right, left
        if b_unit.dimension == "scalar":
            return a * b, a_unit.text, f"{left} × {right}"
        if b_unit.dimension == "percent":
            unit = a_unit.text
            return a * b / _HUNDRED, unit, f"{left} × ({right} = {_decimal_text(b / _HUNDRED)})"
        raise ValueError("相乘需要至少一项无量纲或百分比操作数")

    if op == "divide" and b_unit.dimension == "scalar" and a_unit.dimension != "scalar":
        if b == _ZERO:
            raise ValueError("分母不能为 0")
        return a / b, a_unit.text, f"{left} ÷ {right}"

    result_unit = _compatible(a_unit, b_unit, first.get("ref"), second.get("ref"))
    aligned_b = b.scaleb(b_unit.scale - a_unit.scale)
    left = _as_decimal(a, first["value"], a_unit, result_unit)
    right = _as_decimal(aligned_b, second["value"], b_unit, result_unit)
    if op == "add":
        return a + aligned_b, result_unit, f"{left} + {right}"
    if op == "subtract":
        return a - aligned_b, result_unit, f"{left} − {right}"
    if op == "pp_diff":
        if a_unit.dimension != "percent":
            raise ValueError("百分点差需要两个百分比")
        return a - aligned_b, "个百分点", f"{left} − {right}"
    if op == "yoy_growth":
        return relative_percent(a, aligned_b), "%", f"({left} − {right}) ÷ {right} × 100"
    if aligned_b == _ZERO:
        raise ValueError("分母不能为 0")
    if op == "ratio_percent":
        return ratio_percent(a, aligned_b), "%", f"{left} ÷ {right} × 100"
    return a / aligned_b, "", f"{left} ÷ {right}"


def calculate(op: str, operands: list[dict], *, allow_scope_comparison: bool = False) -> dict:
    """Return a verified calculation or a reason with no numeric result."""
    return calculate_with_value(op, operands, allow_scope_comparison=allow_scope_comparison)[0]


def calculate_with_value(op, operands, *, allow_scope_comparison=False):
    """Separate the serializable display result from its unrounded Decimal."""
    try:
        if not isinstance(op, str) or op not in _OPS:
            raise ValueError("不支持的计算操作")
        if not isinstance(operands, list) or len(operands) != 2 or not all(isinstance(x, dict) for x in operands):
            raise ValueError("计算需要两项操作数")
        if any(any(not isinstance(term.get(key, ""), str) for key in ("unit", "scope")) for term in operands):
            raise ValueError("计算单位或口径格式无效")
        with localcontext() as ctx:
            ctx.prec = 220
            value, unit, formula = _calculate(op, operands, allow_scope_comparison)
            if op in {"ratio_percent", "yoy_growth"}:
                text = _decimal_text(value, 2)
            elif op == "divide" and value.as_tuple().exponent < -10:
                text = _decimal_text(value.quantize(Decimal("0.0000000001"), rounding=ROUND_HALF_UP))
            else:
                text = _decimal_text(value)
    except (ValueError, TypeError, InvalidOperation) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "操作数或计算精度无效"
        return {"status": "rejected", "computed_value": None, "result_unit": "", "formula": "", "reason": reason}, None
    return {"status": "verified", "computed_value": text, "result_unit": unit,
            "formula": f"{formula} = {text}{unit}", "reason": ""}, value
