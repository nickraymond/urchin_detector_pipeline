"""Float text that is the same on CPython and MicroPython.

Purpose
  The Pi camera (CPython) writes and reads floats as `repr()` and `float()`
  do there: shortest text that reads back to the same float, and correctly
  rounded parsing. MicroPython's `repr()` and `float()` are not that
  (MicroPython 1.22.1 unix: repr(87.9) -> '87.90000000000001'). The config
  report `<CF>` and the command signature both contain float text, so the N6
  must produce the Pi's text exactly.

  float_repr(f)   -> CPython's repr(f)
  parse_float(s)  -> CPython's float(s) for a JSON number text

Both work with integers only (exact), no tables, no libm beyond ldexp.

Example
  float_repr(87.9) == '87.9';  parse_float('1.50') == 1.5

Assumption: IEEE floats. The mantissa width is measured at import (53 bits
for double, 24 for single), so on a single-precision build float_repr gives
the shortest text for that float type.

Floats that do not keep all their bits (LOSSY). Some MicroPython builds keep
a float inside the object word and give up its lowest bits, so a float is
not always the value it was built from. The N6 is one: on the bench 0.2
came back as 0.20000003 (bench/results/2026-12-21_n6_trg2_95946b8.md).
There float_repr gives the shortest text that parse_float turns back into
the very same float, tried on the board's own floats; if no text of up to 9
digits does (seen only for some subnormals, below about 1.2e-38), the plain
24-bit text is given. A number written with up to 6 significant digits and
within the normal 32-bit range (about 1.2e-38 to 3.4e38) then comes back as
the Pi writes it (0.2 -> '0.2'); one with more digits can come back shorter
than the Pi's text, because the board cannot tell it from its neighbours.
Known limitation: needs arbitrary-size integers (MicroPython builds with
MICROPY_LONGINT_IMPL_MPZ; the unix port and the OpenMV builds have it).
"""
try:
    from math import ldexp
except ImportError:                     # pragma: no cover
    ldexp = None

MANT_BITS = 53 if 1.0 + 2.0 ** -52 != 1.0 else 24
MIN_EXP = -1074 if MANT_BITS == 53 else -149         # exponent of the smallest subnormal
MAX_EXP = 1024 if MANT_BITS == 53 else 128
LOSSY_DIGITS = 9                # a 24-bit float needs at most 9 digits


def _keeps_bits():
    """Does a float built from a full-width integer come back as that integer?"""
    if ldexp is None:
        return True
    for q in ((1 << MANT_BITS) - 1, (1 << (MANT_BITS - 1)) + 1, (0xCCCCCD << (MANT_BITS - 24)) + 1):
        if int(float(q)) != q or int(ldexp(ldexp(float(q), -30), 30)) != q:
            return False
    return True


def _bits(n):
    """Number of bits in a positive int (no int.bit_length on MicroPython)."""
    count = 0
    while n >= 1 << 64:
        n >>= 64
        count += 64
    while n:
        n >>= 1
        count += 1
    return count


def _exact(f):
    """Positive finite f -> (m, k) with f == m / 2**k exactly, m and k ints."""
    k = 0
    while f != int(f):                  # doubling a float is exact
        f *= 2
        k += 1
    return int(f), k


def _text(sign, d, x):
    """Digits d (an int) whose first digit has decimal exponent x, written
    the way CPython's repr() lays a float out."""
    digits = str(d)
    while len(digits) > 1 and digits[-1] == "0":
        digits = digits[:-1]
    if -4 <= x < 16:
        if x < 0:
            return sign + "0." + "0" * (-x - 1) + digits
        if len(digits) <= x + 1:
            return sign + digits + "0" * (x + 1 - len(digits)) + ".0"
        return sign + digits[:x + 1] + "." + digits[x + 1:]
    text = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    ex = str(-x if x < 0 else x)
    return sign + text + "e" + ("-" if x < 0 else "+") + ("0" + ex if len(ex) < 2 else ex)


def _lossy_repr(a, sign):
    """Shortest text that parse_float turns back into the positive float `a`
    on this board, or None if none of up to LOSSY_DIGITS digits does."""
    m, k = _exact(a)
    e10 = ((_bits(m) - 1 - k) * 30103) // 100000       # floor(log10 a), maybe one too small
    for p in range(1, LOSSY_DIGITS + 1):
        for x in (e10, e10 + 1):
            q = x - p + 1                              # candidate = d * 10**q
            num, den = m, 1 << k
            if q >= 0:
                den *= 10 ** q
            else:
                num *= 10 ** -q
            d0 = num // den
            best = None
            for d in (d0, d0 + 1):                     # the two p-digit numbers around a
                if not 10 ** (p - 1) <= d < 10 ** p:
                    continue
                text = _text("", d, x)
                if parse_float(text) != a:
                    continue
                dist = d * den - num
                if dist < 0:
                    dist = -dist
                if best is None or dist < best[0]:
                    best = (dist, text)
            if best is not None:
                return sign + best[1]
    return None


def float_repr(f):
    """CPython's repr() of a float."""
    if f != f:
        return "nan"
    if f - f != 0:
        return "inf" if f > 0 else "-inf"
    if f == 0:
        return "-0.0" if str(f)[0] == "-" else "0.0"
    sign = "-" if f < 0 else ""
    if LOSSY:
        text = _lossy_repr(-f if f < 0 else f, sign)
        if text is not None:
            return text
    m, k = _exact(-f if f < 0 else f)
    # f = m / 2**k. Unit in the last place: 2**u
    e2 = _bits(m) - 1 - k                              # floor(log2 f)
    u = e2 - (MANT_BITS - 1)
    if u < MIN_EXP:
        u = MIN_EXP
    # work in units of 2**(u-2): f = F units, half an ulp = 2 units
    shift = k + u - 2
    F = m >> shift if shift >= 0 else m << -shift      # exact: m has enough trailing zeros
    mant = F >> 2
    even = mant % 2 == 0
    low = 1 if (mant == 1 << (MANT_BITS - 1) and u > MIN_EXP) else 2   # narrower below a power of two
    lo, hi = F - low, F + 2                            # round-trip interval, in units
    # scale so that everything is an integer over a power of ten
    # value(units) * 2**(u-2) ; pick p significant digits
    e10 = (e2 * 30103) // 100000                       # floor(log10 f), maybe one too small
    best = None
    for p in range(1, 18):
        for x in (e10, e10 + 1):                       # decimal exponent of the first digit
            # candidate = d * 10**(x - p + 1), d an integer of p digits
            q = x - p + 1
            # d ~= F * 2**(u-2) / 10**q ; write as num / den
            num, den = F, 1
            if u - 2 >= 0:
                num <<= u - 2
            else:
                den <<= 2 - u
            if q >= 0:
                den *= 10 ** q
            else:
                num *= 10 ** -q
            d0 = num // den
            for d in (d0, d0 + 1):
                if not 10 ** (p - 1) <= d < 10 ** p:
                    continue
                # compare d * den with lo / hi scaled the same way (lo * num / F)
                left = d * den * F
                a, b = lo * num, hi * num
                inside = (a < left < b) or (even and (left == a or left == b))
                if inside:
                    dist = left - F * num
                    if dist < 0:
                        dist = -dist
                    # distances compare as dist / num (num differs with x)
                    if best is not None:
                        c = dist * best[3] - best[0] * num
                    if best is None or c < 0 or (c == 0 and d % 2 == 0):
                        best = (dist, d, x, num)
        if best is not None:
            break
    return _text(sign, best[1], best[2])


def _parse(text, bits, min_exp, max_exp):
    """A JSON number text as a float of `bits` mantissa bits, in integers:
    -> (neg, q, sh), the value being q / 2**sh, correctly rounded (half to
    even). q is 0 for zero and None for a value too large for that float."""
    s = text
    neg = s[0] == "-"
    if neg:
        s = s[1:]
    exp = 0
    for mark in ("e", "E"):
        if mark in s:
            s, e = s.split(mark)
            exp = int(e)
            break
    frac = ""
    if "." in s:
        s, frac = s.split(".")
    digits = (s + frac).lstrip("0")
    exp -= len(frac)
    if not digits:
        return neg, 0, 0
    if exp + len(digits) > 400:                        # far beyond the largest float
        return neg, None, 0
    if exp + len(digits) < -400:
        return neg, 0, 0
    n = int(digits)
    if exp >= 0:
        n, d = n * 10 ** exp, 1
    else:
        d = 10 ** -exp
    sh = bits - (_bits(n) - _bits(d))                  # quotient gets bits or bits+1 bits
    while True:
        if sh > -min_exp:
            sh = -min_exp                              # subnormal: fewer bits, unit 2**min_exp
        q, r = divmod(n << sh, d) if sh >= 0 else divmod(n, d << -sh)
        if q >> bits and sh > -max_exp:                # one bit too many
            sh -= 1
            continue
        break
    den = d if sh >= 0 else d << -sh
    if 2 * r > den or (2 * r == den and q % 2):
        q += 1
    if _bits(q) - sh > max_exp:
        return neg, None, 0
    return neg, q, sh


def parse_float(text):
    """CPython's float() of a JSON number text ([-]digits[.digits][e[+-]digits]).
    Correctly rounded (half to even); overflow gives inf, like CPython."""
    neg, q, sh = _parse(text, MANT_BITS, MIN_EXP, MAX_EXP)
    if q is None:
        value = float("inf")
    elif q == 0:
        value = 0.0
    else:
        value = ldexp(float(q), -sh)
    return -value if neg else value


def pi_ratio(f):
    """Finite float, zero or more -> (n, den), n / den being the value the Pi's
    64-bit float holds for the same number. With 64-bit floats that is f
    itself. On a board with smaller floats (the N6) it is the 64-bit float
    of f's text (float_repr), so text made by rounding it (wire.fixed) is
    the Pi's for any number of up to 6 significant digits."""
    if MANT_BITS == 53:
        m, k = _exact(f)
        return m, 1 << k
    _neg, q, sh = _parse(float_repr(f), 53, -1074, 1024)
    if q is None:                       # cannot happen for a finite 32-bit float
        m, k = _exact(f)
        return m, 1 << k
    return (q, 1 << sh) if sh >= 0 else (q << -sh, 1)


LOSSY = not _keeps_bits()
