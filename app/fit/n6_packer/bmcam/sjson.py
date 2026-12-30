"""Strict JSON for commands: the same accept / reject as the Pi camera.

Purpose
  The Pi decodes a command with CPython's json.loads plus hooks: no NaN or
  Infinity, no duplicate keys, integers within +-2**53, finite floats.
  MicroPython's json has no such hooks, does not see duplicate keys, parses
  floats inexactly and does not keep key order. This module is a small parser
  and writer that behave the same on both.

  loads(text)        -> value, or ValueError (text: ASCII str)
  dumps(value)       -> compact JSON, keys in the order given
  canonical(value)   -> compact JSON, keys sorted (the signature input)

Objects come back as OrderedDict where the platform has it, so "the first
bad key" is the same key on both Pythons.

Example
  loads('{"id":7,"c":"ping"}')["c"] == "ping"

Known limitations: input is at most a few hundred bytes (one command); the
parser is iterative, so nesting depth is bounded by memory, not the stack.
A lone \\ud800-style surrogate escape is kept as one character where the
platform allows it.
"""
from bmcam.floats import float_repr, parse_float

try:
    from collections import OrderedDict as _Obj
except ImportError:                     # pragma: no cover
    _Obj = dict

Obj = _Obj                              # the object type loads() returns
MAX_ABS_INT = 2 ** 53
_WS = " \t\n\r"
_DIGITS = "0123456789"
_HEX = "0123456789abcdefABCDEF"
_ESC = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


def _ws(s, i):
    while i < len(s) and s[i] in _WS:
        i += 1
    return i


def _u4(s, i):
    h = s[i:i + 4]
    if len(h) != 4:
        raise ValueError("bad \\u escape")
    for c in h:
        if c not in _HEX:
            raise ValueError("bad \\u escape")
    return int(h, 16)


def _string(s, i):
    """s[i] is the opening quote -> (text, index after the closing quote)."""
    out = []
    i += 1
    while True:
        c = s[i]
        if c == '"':
            return "".join(out), i + 1
        if c == "\\":
            e = s[i + 1]
            if e == "u":
                cp = _u4(s, i + 2)
                i += 6
                if 0xD800 <= cp < 0xDC00 and s[i:i + 2] == "\\u":
                    lo = _u4(s, i + 2)
                    if 0xDC00 <= lo < 0xE000:
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                        i += 6
                out.append(chr(cp))
                continue
            if e not in _ESC:
                raise ValueError("bad escape")
            out.append(_ESC[e])
            i += 2
            continue
        if ord(c) < 0x20:
            raise ValueError("control character in string")
        out.append(c)
        i += 1


def _number(s, i):
    j = i
    if s[j] == "-":
        j += 1
    if j >= len(s) or s[j] not in _DIGITS:
        raise ValueError("bad number")
    if s[j] == "0":
        j += 1
    else:
        while j < len(s) and s[j] in _DIGITS:
            j += 1
    is_float = False
    if j + 1 < len(s) and s[j] == "." and s[j + 1] in _DIGITS:
        is_float = True
        j += 1
        while j < len(s) and s[j] in _DIGITS:
            j += 1
    if j < len(s) and s[j] in "eE":
        k = j + 1
        if k < len(s) and s[k] in "+-":
            k += 1
        if k < len(s) and s[k] in _DIGITS:
            is_float = True
            while k < len(s) and s[k] in _DIGITS:
                k += 1
            j = k
    text = s[i:j]
    if is_float:
        value = parse_float(text)
        if value - value != 0:
            raise ValueError(text + " is not finite")
        return value, j
    value = int(text)
    if value > MAX_ABS_INT or value < -MAX_ABS_INT:
        raise ValueError(text + " is too large")
    return value, j


def _scalar(s, i):
    c = s[i]
    if c == '"':
        return _string(s, i)
    if c == "-" or c in _DIGITS:
        return _number(s, i)            # "-Infinity" fails here: no digit after the sign
    for word, value in (("true", True), ("false", False), ("null", None)):
        if s[i:i + len(word)] == word:
            return value, i + len(word)
    raise ValueError("unexpected text")          # includes NaN and Infinity


def _key(s, i, top):
    if s[i] != '"':
        raise ValueError("object key must be a string")
    top[1], i = _string(s, i)
    i = _ws(s, i)
    if s[i] != ":":
        raise ValueError("expected ':'")
    return _ws(s, i + 1)


def loads(s):
    """Strict JSON text -> value. Raises ValueError on anything CPython's
    json.loads (with the Pi's hooks) refuses."""
    try:
        return _loads(s)
    except IndexError:
        raise ValueError("unexpected end of JSON")


def _loads(s):
    stack = []                          # [container, pending key]
    i = _ws(s, 0)
    while True:
        c = s[i]
        if c == "{":
            i = _ws(s, i + 1)
            if s[i] != "}":
                stack.append([_Obj(), None])
                i = _key(s, i, stack[-1])
                continue
            value, i = _Obj(), i + 1
        elif c == "[":
            i = _ws(s, i + 1)
            if s[i] != "]":
                stack.append([[], None])
                continue
            value, i = [], i + 1
        else:
            value, i = _scalar(s, i)
        while True:                     # attach the finished value
            if not stack:
                if _ws(s, i) != len(s):
                    raise ValueError("extra data")
                return value
            top = stack[-1]
            box = top[0]
            i = _ws(s, i)
            if isinstance(box, list):
                box.append(value)
                if s[i] == ",":
                    i = _ws(s, i + 1)
                    break
                if s[i] != "]":
                    raise ValueError("expected ',' or ']'")
            else:
                if top[1] in box:
                    raise ValueError("duplicate key")
                box[top[1]] = value
                if s[i] == ",":
                    i = _key(s, _ws(s, i + 1), top)
                    break
                if s[i] != "}":
                    raise ValueError("expected ',' or '}'")
            value, i = box, i + 1
            stack.pop()


def _str(text):
    out = ['"']
    for ch in text:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif 0x20 <= o < 0x7F:
            out.append(ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif o < 0x10000:
            out.append("\\u{:04x}".format(o))
        else:
            o -= 0x10000
            out.append("\\u{:04x}\\u{:04x}".format(0xD800 + (o >> 10), 0xDC00 + (o & 0x3FF)))
    out.append('"')
    return "".join(out)


def _dump(value, sort, out):
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, int):
        out.append(str(value))
    elif isinstance(value, float):
        if value - value != 0:
            raise ValueError("not finite")
        out.append(float_repr(value))
    elif isinstance(value, str):
        out.append(_str(value))
    elif isinstance(value, (list, tuple)):
        out.append("[")
        for n, item in enumerate(value):
            if n:
                out.append(",")
            _dump(item, sort, out)
        out.append("]")
    elif isinstance(value, dict):
        keys = sorted(value) if sort else list(value)
        out.append("{")
        for n, key in enumerate(keys):
            if n:
                out.append(",")
            out.append(_str(key))
            out.append(":")
            _dump(value[key], sort, out)
        out.append("}")
    else:
        raise ValueError("cannot write this type as JSON")


def dumps(value):
    """Compact JSON, ASCII only, keys in the order the dict gives them."""
    out = []
    _dump(value, False, out)
    return "".join(out)


def canonical(value):
    """Compact JSON, ASCII only, keys sorted at every level."""
    out = []
    _dump(value, True, out)
    return "".join(out)
