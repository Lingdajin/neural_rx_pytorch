"""JSON/JSON5 实验配置文件读写、预设模型配置选择与运行时配置解析工具。

供训练、验证、推理、星座导出与参数统计脚本读取或持久化模型、训练、数据集划分及
损失函数权重配置，并统一处理 ``--config``、``--model`` 与检查点内嵌配置之间的优先级。
配置读取内置零依赖 JSON5 解析器（支持 ``//``、``/* ... */`` 注释、尾随逗号、单引号
字符串、无引号标识符键名与 JSON5 数值字面量），同时完全兼容标准 RFC 8259 JSON。
"""

from __future__ import annotations

import copy
import json
import math
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .receivers import (
    DEFAULT_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE,
    MODEL_ALIASES,
    adapt_model_config,
    normalize_architecture,
)

REQUIRED_CONFIG_SECTIONS = frozenset({"model", "training", "split", "loss"})
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
PRESET_CONFIG_FILES: dict[str, Path] = {
    DEFAULT_ARCHITECTURE: CONFIG_DIR / "default_2x2.json",
    LEGACY_CNN_ARCHITECTURE: CONFIG_DIR / "joint_dmrs_cgnn_2x2.json",
}

_JSON5_WHITESPACE = frozenset("\t\n\v\f\r \u00a0\u2028\u2029\ufeff")
_JSON5_LINE_TERMINATORS = frozenset("\n\r\u2028\u2029")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_ID_START_CATEGORIES = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Nl"})
_ID_CONTINUE_CATEGORIES = _ID_START_CATEGORIES | frozenset({"Mn", "Mc", "Nd", "Pc"})
_SIMPLE_ESCAPES: dict[str, str] = {
    "'": "'",
    '"': '"',
    "\\": "\\",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}


class _JSON5Parser:
    """零依赖递归下降 JSON5 解析器。

    按 JSON5 规范（https://spec.json5.org/）解析文本，支持单/多行注释、对象与数组
    尾随逗号、单/双引号及跨行续行字符串、无引号 ECMAScript 标识符键名，以及十六进制、
    前导/尾随小数点、显式正号、`Infinity` 与 `NaN` 数值字面量。
    """

    def __init__(self, text: str) -> None:
        """初始化解析器游标状态。

        Args:
            text: 待解析的完整 JSON5 字符串。
        """
        self.text = text
        self.length = len(text)
        self.pos = 0

    def _error(self, message: str, index: int | None = None) -> ValueError:
        """构造带 1-based 行号与列号的语法错误异常。"""
        offset = self.pos if index is None else index
        line = self.text.count("\n", 0, offset) + 1
        last_newline = self.text.rfind("\n", 0, offset)
        col = offset - last_newline
        return ValueError(f"Invalid JSON5: {message} (line {line}, col {col})")

    @staticmethod
    def _is_whitespace(ch: str) -> bool:
        """判断字符是否属于 JSON5 空白符集合。"""
        return ch in _JSON5_WHITESPACE or unicodedata.category(ch) == "Zs"

    @staticmethod
    def _is_id_start(ch: str) -> bool:
        """判断字符是否可作为 ECMAScript 标识符首字符。"""
        return ch in ("$", "_") or unicodedata.category(ch) in _ID_START_CATEGORIES

    @staticmethod
    def _is_id_continue(ch: str) -> bool:
        """判断字符是否可作为 ECMAScript 标识符后续字符。"""
        return (
            ch in ("$", "_", "\u200c", "\u200d")
            or unicodedata.category(ch) in _ID_CONTINUE_CATEGORIES
        )

    def _skip_ws_and_comments(self) -> None:
        """跳过当前位置起连续的空白字符、单行注释与块注释。"""
        text = self.text
        length = self.length
        while self.pos < length:
            ch = text[self.pos]
            if self._is_whitespace(ch):
                self.pos += 1
                continue
            if ch == "/" and self.pos + 1 < length:
                nxt = text[self.pos + 1]
                if nxt == "/":
                    self.pos += 2
                    while self.pos < length and text[self.pos] not in _JSON5_LINE_TERMINATORS:
                        self.pos += 1
                    continue
                if nxt == "*":
                    start = self.pos
                    end = text.find("*/", self.pos + 2)
                    if end == -1:
                        raise self._error("unterminated block comment", start)
                    self.pos = end + 2
                    continue
            break

    def parse(self) -> Any:
        """解析整段 JSON5 文本并校验末尾不存在多余字符。

        Returns:
            解析得到的 Python 基础对象（``dict``、``list``、``str``、``int``、``float``、
            ``bool`` 或 ``None``）。

        Raises:
            ValueError: 文本为空、存在语法错误或根值后存在非法尾随内容时抛出。
        """
        self._skip_ws_and_comments()
        if self.pos >= self.length:
            raise self._error("empty input")
        value = self._parse_value()
        self._skip_ws_and_comments()
        if self.pos < self.length:
            raise self._error(f"unexpected trailing character {self.text[self.pos]!r}")
        return value

    def _parse_value(self) -> Any:
        """解析当前位置的单个 JSON5 值。"""
        if self.pos >= self.length:
            raise self._error("unexpected end of input")
        ch = self.text[self.pos]
        if ch == "{":
            return self._parse_object()
        if ch == "[":
            return self._parse_array()
        if ch in ('"', "'"):
            return self._parse_string()
        if ch == "t" and self._consume_keyword("true"):
            return True
        if ch == "f" and self._consume_keyword("false"):
            return False
        if ch == "n" and self._consume_keyword("null"):
            return None
        return self._parse_number()

    def _consume_keyword(self, keyword: str) -> bool:
        """尝试匹配完整关键字，避免将 ``trueValue`` 等标识符误判为布尔字面量。"""
        end = self.pos + len(keyword)
        if not self.text.startswith(keyword, self.pos):
            return False
        if end < self.length and self._is_id_continue(self.text[end]):
            return False
        self.pos = end
        return True

    def _parse_object(self) -> dict[str, Any]:
        """解析 JSON5 对象（允许无引号标识符键名与末尾尾随逗号）。"""
        self.pos += 1  # 跳过 '{'
        result: dict[str, Any] = {}
        self._skip_ws_and_comments()
        if self.pos < self.length and self.text[self.pos] == "}":
            self.pos += 1
            return result

        while True:
            if self.pos >= self.length:
                raise self._error("unterminated object")
            ch = self.text[self.pos]
            if ch in ('"', "'"):
                key = self._parse_string()
            else:
                key = self._parse_identifier_name()
            self._skip_ws_and_comments()
            if self.pos >= self.length or self.text[self.pos] != ":":
                raise self._error("expected ':' after object key")
            self.pos += 1
            self._skip_ws_and_comments()
            result[key] = self._parse_value()
            self._skip_ws_and_comments()
            if self.pos >= self.length:
                raise self._error("unterminated object")
            delim = self.text[self.pos]
            if delim == ",":
                self.pos += 1
                self._skip_ws_and_comments()
                if self.pos < self.length and self.text[self.pos] == "}":
                    self.pos += 1
                    return result
            elif delim == "}":
                self.pos += 1
                return result
            else:
                raise self._error(f"expected ',' or '}}' in object, got {delim!r}")

    def _parse_array(self) -> list[Any]:
        """解析 JSON5 数组（允许末尾尾随逗号）。"""
        self.pos += 1  # 跳过 '['
        result: list[Any] = []
        self._skip_ws_and_comments()
        if self.pos < self.length and self.text[self.pos] == "]":
            self.pos += 1
            return result

        while True:
            result.append(self._parse_value())
            self._skip_ws_and_comments()
            if self.pos >= self.length:
                raise self._error("unterminated array")
            delim = self.text[self.pos]
            if delim == ",":
                self.pos += 1
                self._skip_ws_and_comments()
                if self.pos < self.length and self.text[self.pos] == "]":
                    self.pos += 1
                    return result
            elif delim == "]":
                self.pos += 1
                return result
            else:
                raise self._error(f"expected ',' or ']' in array, got {delim!r}")

    def _read_hex_escape(self, count: int) -> int:
        """读取固定长度的十六进制转义码点。"""
        start = self.pos
        end = start + count
        if end > self.length:
            raise self._error(f"incomplete {count}-digit hex escape", start)
        hex_str = self.text[start:end]
        if any(ch not in _HEX_DIGITS for ch in hex_str):
            raise self._error(f"invalid hex escape {hex_str!r}", start)
        self.pos = end
        return int(hex_str, 16)

    def _read_unicode_escape(self) -> str:
        """读取 ``\\uXXXX``（并合并 UTF-16 代理对）为对应字符。"""
        code_unit = self._read_hex_escape(4)
        # 遇到高代理项且紧跟低代理项时合并为单个补充平面 Unicode 字符。
        if 0xD800 <= code_unit <= 0xDBFF and self.text.startswith("\\u", self.pos):
            saved_pos = self.pos
            self.pos += 2
            low = self._read_hex_escape(4)
            if 0xDC00 <= low <= 0xDFFF:
                code_point = 0x10000 + ((code_unit - 0xD800) << 10) + (low - 0xDC00)
                return chr(code_point)
            self.pos = saved_pos
        return chr(code_unit)

    def _parse_string(self) -> str:
        """解析双引号或单引号字符串，支持 JSON5 全部转义与行尾续行。"""
        quote = self.text[self.pos]
        start = self.pos
        self.pos += 1
        chars: list[str] = []
        while self.pos < self.length:
            ch = self.text[self.pos]
            if ch == quote:
                self.pos += 1
                return "".join(chars)
            if ch in ("\n", "\r"):
                raise self._error("unescaped newline in string literal")
            if ch != "\\":
                chars.append(ch)
                self.pos += 1
                continue

            self.pos += 1
            if self.pos >= self.length:
                raise self._error("unterminated escape sequence", start)
            esc = self.text[self.pos]
            self.pos += 1
            if esc in _SIMPLE_ESCAPES:
                chars.append(_SIMPLE_ESCAPES[esc])
            elif esc == "0":
                if self.pos < self.length and self.text[self.pos].isdigit():
                    raise self._error("octal escape sequences are not allowed in JSON5")
                chars.append("\0")
            elif esc == "x":
                chars.append(chr(self._read_hex_escape(2)))
            elif esc == "u":
                chars.append(self._read_unicode_escape())
            elif esc == "\r":
                if self.pos < self.length and self.text[self.pos] == "\n":
                    self.pos += 1
            elif esc in ("\n", "\u2028", "\u2029"):
                # 反斜杠紧跟行终止符构成 JSON5 字符串跨行续行，不产生字符。
                continue
            elif esc in "123456789":
                raise self._error(f"invalid numeric escape \\{esc}")
            else:
                chars.append(esc)
        raise self._error("unterminated string literal", start)

    def _parse_identifier_name(self) -> str:
        """解析 JSON5 无引号对象键名（ECMAScript IdentifierName）。"""
        chars: list[str] = []
        first = True
        while self.pos < self.length:
            ch = self.text[self.pos]
            if ch == "\\" and self.text.startswith("\\u", self.pos):
                esc_pos = self.pos
                self.pos += 2
                decoded = self._read_unicode_escape()
                valid = self._is_id_start(decoded) if first else self._is_id_continue(decoded)
                if not valid:
                    raise self._error(f"invalid identifier escape {decoded!r}", esc_pos)
                chars.append(decoded)
                first = False
                continue
            valid = self._is_id_start(ch) if first else self._is_id_continue(ch)
            if not valid:
                break
            chars.append(ch)
            self.pos += 1
            first = False
        if not chars:
            raise self._error(f"expected object key, got {self.text[self.pos]!r}")
        return "".join(chars)

    def _parse_number(self) -> int | float:
        """解析 JSON5 数值（含符号、十六进制、前导/尾随小数点、`Infinity` 与 `NaN`）。"""
        start = self.pos
        sign = 1
        if self.text[self.pos] == "+":
            self.pos += 1
        elif self.text[self.pos] == "-":
            sign = -1
            self.pos += 1
        if self.pos >= self.length:
            raise self._error("incomplete number literal", start)

        if self._consume_keyword("Infinity"):
            return float("inf") if sign > 0 else float("-inf")
        if self._consume_keyword("NaN"):
            return math.nan

        # 十六进制整数字面量：0x... / 0X...
        if self.text.startswith(("0x", "0X"), self.pos):
            self.pos += 2
            hex_start = self.pos
            while self.pos < self.length and self.text[self.pos] in _HEX_DIGITS:
                self.pos += 1
            if self.pos == hex_start:
                raise self._error("incomplete hexadecimal literal", start)
            return sign * int(self.text[hex_start : self.pos], 16)

        num_start = self.pos
        has_int_digits = False
        has_dot = False
        has_frac_digits = False
        has_exp = False

        if self.text[self.pos] == "0":
            has_int_digits = True
            self.pos += 1
            if self.pos < self.length and self.text[self.pos].isdigit():
                raise self._error("leading zeros are not allowed in decimal numbers", start)
        elif self.text[self.pos].isdigit():
            has_int_digits = True
            while self.pos < self.length and self.text[self.pos].isdigit():
                self.pos += 1

        if self.pos < self.length and self.text[self.pos] == ".":
            has_dot = True
            self.pos += 1
            frac_start = self.pos
            while self.pos < self.length and self.text[self.pos].isdigit():
                self.pos += 1
            has_frac_digits = self.pos > frac_start

        if not has_int_digits and not has_frac_digits:
            raise self._error(f"unexpected token {self.text[start]!r}", start)

        if self.pos < self.length and self.text[self.pos] in ("e", "E"):
            has_exp = True
            self.pos += 1
            if self.pos < self.length and self.text[self.pos] in ("+", "-"):
                self.pos += 1
            exp_start = self.pos
            while self.pos < self.length and self.text[self.pos].isdigit():
                self.pos += 1
            if self.pos == exp_start:
                raise self._error("incomplete exponent in number literal", start)

        if self.pos < self.length and self._is_id_continue(self.text[self.pos]):
            raise self._error(f"unexpected character {self.text[self.pos]!r} in number")

        raw = self.text[num_start : self.pos]
        if has_dot or has_exp:
            return sign * float(raw)
        return sign * int(raw)


def loads_json5(text: str) -> Any:
    """将 JSON5（或标准 JSON）字符串解析为 Python 对象。

    Args:
        text: UTF-8 解码后的 JSON5 或标准 JSON 文本。

    Returns:
        解析得到的 Python 对象。

    Raises:
        ValueError: 输入不符合 JSON5 语法规范时抛出。
    """
    return _JSON5Parser(text).parse()


def get_preset_config_path(model_name: str | None = None) -> Path:
    """返回指定模型架构对应的仓库内置预设配置文件路径。

    Args:
        model_name: 可选模型架构名称或短别名（如 ``bilstm``、``cgnn``）；为 ``None`` 时
            返回默认架构 ``rb_axial_bilstm_v1`` 对应的 ``config/default_2x2.json``。

    Returns:
        对应预设 JSON/JSON5 配置文件的绝对路径。

    Raises:
        ValueError: 当 ``model_name`` 不受支持时抛出。
    """
    architecture = (
        DEFAULT_ARCHITECTURE
        if model_name is None
        else normalize_architecture(model_name)
    )
    return PRESET_CONFIG_FILES[architecture]


def _has_required_sections(config: Any) -> bool:
    """判断给定对象是否为包含全部必需顶层配置节的映射。"""
    return isinstance(config, Mapping) and REQUIRED_CONFIG_SECTIONS.issubset(config)


def load_config(path: str | Path) -> dict[str, Any]:
    """加载 JSON/JSON5 配置文件并校验必需顶层配置节是否存在。

    Args:
        path: 配置文件路径，必须指向 UTF-8 编码的 JSON 或 JSON5 文件。

    Returns:
        解析后的配置字典，至少包含 ``model``、``training``、``split`` 和 ``loss`` 四个键。

    Raises:
        ValueError: 当文件语法非法、根节点非 JSON 对象或配置中缺少任一必需顶层节时抛出。
    """
    path = Path(path)
    config = loads_json5(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(
            f"Configuration root must be a JSON object, got {type(config).__name__}."
        )
    missing = REQUIRED_CONFIG_SECTIONS.difference(config)
    if missing:
        raise ValueError(f"Configuration is missing sections: {sorted(missing)}")
    return config


def resolve_runtime_config(
    config_path: str | Path | None = None,
    model_name: str | None = None,
    checkpoint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """综合命令行配置文件、模型选择开关与检查点元数据解析最终运行配置。

    解析规则按以下优先级执行：
    1. 显式传入 ``config_path``：加载该 JSON；若同时传入 ``model_name``，则通过
       ``adapt_model_config`` 将 ``model`` 节切换并适配至目标架构。
    2. 未传入 ``config_path`` 但提供 ``checkpoint``（如评估、推理或续训）：若同时
       传入 ``model_name``，先校验检查点架构与所选模型一致，随后优先沿用检查点内嵌
       ``config``（保留该次训练的实际超参数），否则退回对应架构的内置预设配置。
    3. 二者均未提供（常规新训练或参数统计）：根据 ``model_name`` 加载对应架构的内置
       预设配置文件（未指定 ``model_name`` 时使用默认 ``config/default_2x2.json``）。

    Args:
        config_path: 可选外部 JSON 配置文件路径。
        model_name: 可选命令行模型选择开关值（规范架构标识或短别名）。
        checkpoint: 可选已加载的检查点字典，用于自动读取内嵌配置与校验架构一致性。

    Returns:
        可直接用于实例化模型与运行流程的完整配置字典。

    Raises:
        ValueError: 当 ``model_name`` 非法、配置文件缺少必需节或 ``model_name`` 与
            检查点保存的架构冲突时抛出。
    """
    if config_path is not None:
        config = load_config(config_path)
        if model_name is not None:
            config["model"] = adapt_model_config(config["model"], model_name)
        return config

    if checkpoint is not None:
        raw_ckpt_arch = checkpoint.get("architecture")
        ckpt_arch = (
            normalize_architecture(str(raw_ckpt_arch))
            if raw_ckpt_arch is not None
            and str(raw_ckpt_arch).strip().lower() in MODEL_ALIASES
            else None
        )
        ckpt_config = checkpoint.get("config")
        if model_name is not None:
            requested_arch = normalize_architecture(model_name)
            # 评估或续训显式指定 --model 时，若与检查点实际架构不一致则立即拦截，防止误评。
            if ckpt_arch is not None and ckpt_arch != requested_arch:
                raise ValueError(
                    f"Requested model {model_name!r} ({requested_arch!r}) does not match "
                    f"checkpoint architecture {ckpt_arch!r}."
                )
            if _has_required_sections(ckpt_config):
                config = copy.deepcopy(dict(ckpt_config))
                config["model"] = adapt_model_config(config["model"], requested_arch)
                return config
            return load_config(get_preset_config_path(requested_arch))

        if _has_required_sections(ckpt_config):
            return copy.deepcopy(dict(ckpt_config))
        return load_config(get_preset_config_path(ckpt_arch))

    return load_config(get_preset_config_path(model_name))


def save_config(config: dict[str, Any], path: str | Path) -> None:
    """将配置字典以格式化 JSON 写入目标路径，并在需要时自动创建父目录。

    Args:
        config: 待保存的配置字典。
        path: 输出 JSON 文件路径。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)


