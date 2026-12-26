//! Numbers: arithmetic that never wraps or gives NaN, and the functions of
//! mathematics. Only the basic operations of `f64` are used, so the results
//! are the same bits on every platform.

/// A whole number or one with a fraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Num {
    Int(i64),
    Float(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathError {
    Overflow,
    DivideByZero,
    /// No result, such as the root of a negative number.
    Domain(&'static str),
}

const TOO_LARGE: MathError = MathError::Domain("the result is too large for a number");

/// `value`, if it is a number at all.
pub fn finite(value: f64) -> Result<Num, MathError> {
    if value.is_finite() {
        Ok(Num::Float(value))
    } else {
        Err(TOO_LARGE)
    }
}

impl Num {
    pub fn to_f64(self) -> f64 {
        match self {
            Num::Int(n) => n as f64,
            Num::Float(f) => f,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arith {
    Add,
    Sub,
    Mul,
    Div,
    /// The sign is that of the divisor.
    Mod,
}

pub fn arith(op: Arith, a: Num, b: Num) -> Result<Num, MathError> {
    if let (Num::Int(a), Num::Int(b)) = (a, b) {
        let result = match op {
            Arith::Add => a.checked_add(b),
            Arith::Sub => a.checked_sub(b),
            Arith::Mul => a.checked_mul(b),
            Arith::Div => {
                if b == 0 {
                    return Err(MathError::DivideByZero);
                }
                let rest = a.checked_rem(b).ok_or(MathError::Overflow)?;
                if rest != 0 {
                    return finite(a as f64 / b as f64);
                }
                a.checked_div(b)
            }
            Arith::Mod => {
                if b == 0 {
                    return Err(MathError::DivideByZero);
                }
                // `wrapping_rem` is exact here: the only wrap is MIN % -1 = 0.
                let rest = a.wrapping_rem(b);
                Some(if rest != 0 && (rest < 0) != (b < 0) {
                    rest + b
                } else {
                    rest
                })
            }
        };
        return result.map(Num::Int).ok_or(MathError::Overflow);
    }
    let (a, b) = (a.to_f64(), b.to_f64());
    finite(match op {
        Arith::Add => a + b,
        Arith::Sub => a - b,
        Arith::Mul => a * b,
        Arith::Div | Arith::Mod if b == 0.0 => return Err(MathError::DivideByZero),
        Arith::Div => a / b,
        Arith::Mod => {
            let rest = a % b;
            if rest != 0.0 && (rest < 0.0) != (b < 0.0) {
                rest + b
            } else {
                rest
            }
        }
    })
}

pub fn neg(a: Num) -> Result<Num, MathError> {
    match a {
        Num::Int(n) => n.checked_neg().map(Num::Int).ok_or(MathError::Overflow),
        Num::Float(f) => Ok(Num::Float(-f)),
    }
}

pub fn abs(a: Num) -> Result<Num, MathError> {
    match a {
        Num::Int(n) => n.checked_abs().map(Num::Int).ok_or(MathError::Overflow),
        Num::Float(f) => Ok(Num::Float(if f < 0.0 { -f } else { f + 0.0 })),
    }
}

/// `a` to the power `b`; exact for whole numbers and a power not below 0.
pub fn power(a: Num, b: Num) -> Result<Num, MathError> {
    if let (Num::Int(a), Num::Int(b)) = (a, b) {
        if b >= 0 {
            return match a {
                0 => Ok(Num::Int(i64::from(b == 0))),
                1 => Ok(Num::Int(1)),
                -1 => Ok(Num::Int(if b % 2 == 0 { 1 } else { -1 })),
                _ => u32::try_from(b)
                    .ok()
                    .and_then(|b| a.checked_pow(b))
                    .map(Num::Int)
                    .ok_or(MathError::Overflow),
            };
        }
    }
    let (x, y) = (a.to_f64(), b.to_f64());
    if x == 0.0 && y < 0.0 {
        return Err(MathError::DivideByZero);
    }
    if x < 0.0 && floor(y) != y {
        return Err(MathError::Domain(
            "a negative number has no power with a fraction",
        ));
    }
    finite(powf(x, y))
}

fn powf(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x == 0.0 {
        return 0.0;
    }
    let whole = floor(y) == y;
    // Small whole powers by multiplying, which is exact where it can be.
    if whole && y > -65.0 && y < 65.0 {
        let mut result = 1.0;
        let mut base = x;
        let mut n = (if y < 0.0 { -y } else { y }) as u32;
        while n > 0 {
            if n & 1 == 1 {
                result *= base;
            }
            base *= base;
            n >>= 1;
        }
        if y > 0.0 {
            return result;
        }
        if result.is_finite() && result != 0.0 {
            return 1.0 / result;
        }
    }
    let size = exp(y * ln(if x < 0.0 { -x } else { x }));
    // Every number of 2^53 or more is even.
    let odd = whole && y > -9.0e15 && y < 9.0e15 && (y as i64) & 1 == 1;
    if x < 0.0 && odd {
        -size
    } else {
        size
    }
}

/// The largest whole number not above `x`.
pub fn floor(x: f64) -> f64 {
    // From 2^52 on every number is whole.
    if !(-4.503_599_627_370_496e15..4.503_599_627_370_496e15).contains(&x) {
        return x;
    }
    let t = x as i64 as f64;
    if t > x {
        t - 1.0
    } else {
        t
    }
}

/// The nearest whole number, halves away from zero.
pub fn round(x: f64) -> f64 {
    let size = if x < 0.0 { -x } else { x };
    let mut whole = floor(size);
    if size - whole >= 0.5 {
        whole += 1.0;
    }
    if x < 0.0 {
        -whole
    } else {
        whole
    }
}

/// `x` as a whole number, if it is inside the range of one.
pub fn to_int(x: f64) -> Result<i64, MathError> {
    if (i64::MIN as f64..-(i64::MIN as f64)).contains(&x) {
        Ok(x as i64)
    } else {
        Err(MathError::Overflow)
    }
}

/// 2 to the power `n`, for `n` from -1022 to 1023.
fn pow2(n: i64) -> f64 {
    f64::from_bits(((n + 1023) as u64) << 52)
}

/// The root, rounded correctly. NaN below zero.
pub fn sqrt(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let bits = x.to_bits();
    let mut exponent = (bits >> 52) as i64;
    let mut mantissa = bits & ((1 << 52) - 1);
    if exponent == 0 {
        let shift = i64::from(mantissa.leading_zeros()) - 11;
        mantissa <<= shift;
        exponent = 1 - shift;
    } else {
        mantissa |= 1 << 52;
    }
    // x = mantissa * 2^q; shift so that the root has 53 bits and q is even.
    let q = exponent - 1075;
    let shift = if (q - 52) % 2 == 0 { 52 } else { 53 };
    let wide = u128::from(mantissa) << shift;
    let mut root = wide.isqrt();
    if wide - root * root > root {
        root += 1;
    }
    root as u64 as f64 * pow2((q - shift) / 2)
}

const LN2_HI: f64 = 6.931_471_803_691_238e-1;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -745.2 {
        return 0.0;
    }
    let k = floor(x * core::f64::consts::LOG2_E + 0.5);
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut sum = 1.0;
    let mut n = 14.0;
    while n > 1.0 {
        sum = 1.0 + sum * r / n;
        n -= 1.0;
    }
    sum = 1.0 + sum * r;
    let k = k as i64;
    if k > 1023 {
        sum * pow2(1023) * pow2(k - 1023)
    } else if k < -1022 {
        sum * pow2(k + 54) * pow2(-54)
    } else {
        sum * pow2(k)
    }
}

/// The natural logarithm. NaN below zero, minus infinity at zero.
pub fn ln(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let mut bits = x.to_bits();
    let mut k = 0i64;
    if bits >> 52 == 0 {
        bits = (x * pow2(54)).to_bits();
        k = -54;
    }
    k += (bits >> 52) as i64 - 1023;
    let mut m = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let mut series = 0.0;
    let mut n = 25.0;
    while n > 1.0 {
        series = z * (2.0 / n + series);
        n -= 2.0;
    }
    let half = 0.5 * f * f;
    let k = k as f64;
    k * LN2_HI - ((half - (s * (half + series) + k * LN2_LO)) - f)
}

pub fn log10(x: f64) -> f64 {
    let result = ln(x) / core::f64::consts::LN_10;
    // A power of ten gives a whole number.
    let near = round(result);
    if (-22.0..=22.0).contains(&near) && powf(10.0, near) == x {
        near
    } else {
        result
    }
}

/// The product of two numbers without error, as a number and what is left.
fn two_product(a: f64, b: f64) -> (f64, f64) {
    fn halves(x: f64) -> (f64, f64) {
        let scaled = x * 134_217_729.0;
        let high = scaled - (scaled - x);
        (high, x - high)
    }
    let product = a * b;
    let (ah, al) = halves(a);
    let (bh, bl) = halves(b);
    (product, ((ah * bh - product) + ah * bl + al * bh) + al * bl)
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let part = sum - a;
    (sum, (a - (sum - part)) + (b - part))
}

/// pi/2 as three numbers that add to it.
const HALF_PI: [f64; 3] = [
    core::f64::consts::FRAC_PI_2,
    6.123_233_995_736_766e-17,
    -1.497_384_904_859_169_8e-33,
];

/// The largest angle whose place in the circle is still known well.
const MAX_ANGLE: f64 = 1.0e15;

/// `x` as `quadrant * pi/2 + high + low` with `high` within pi/4 of zero.
fn reduce(x: f64) -> (i64, f64, f64) {
    let n = round(x * core::f64::consts::FRAC_2_PI);
    if n == 0.0 {
        return (0, x, 0.0);
    }
    let (a, a_low) = two_product(n, HALF_PI[0]);
    let (b, b_low) = two_product(n, HALF_PI[1]);
    let (s1, t1) = two_sum(x - a, -a_low);
    let (s2, t2) = two_sum(s1, -b);
    let tail = ((t1 + t2) - b_low) - n * HALF_PI[2];
    let (high, low) = two_sum(s2, tail);
    ((n as i64) & 3, high, low)
}

/// Sine and cosine of `high + low`, both within about pi/4 of zero.
fn kernel(high: f64, low: f64) -> (f64, f64) {
    let z = high * high;
    let mut s = 0.0;
    let mut n = 17.0;
    while n > 2.0 {
        s = -z / (n * (n - 1.0)) * (1.0 + s);
        n -= 2.0;
    }
    let sine = high + (high * s + low * (1.0 - 0.5 * z));
    let mut c = 0.0;
    let mut n = 18.0;
    while n > 4.0 {
        c = -z / (n * (n - 1.0)) * (1.0 + c);
        n -= 2.0;
    }
    let half = 0.5 * z;
    let w = 1.0 - half;
    let cosine = w + (((1.0 - w) - half) + (z * z / 24.0 * (1.0 + c) - high * low));
    (sine, cosine)
}

/// Sine and cosine of `x` in radians; NaN for angles beyond 10^15.
pub fn sin_cos(x: f64) -> (f64, f64) {
    if !(-MAX_ANGLE..=MAX_ANGLE).contains(&x) {
        return (f64::NAN, f64::NAN);
    }
    let (quadrant, high, low) = reduce(x);
    let (s, c) = kernel(high, low);
    match quadrant {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// The functions of one number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Function {
    Sqrt,
    Sin,
    Cos,
    Tan,
    Ln,
    Log10,
    Exp,
}

pub fn apply(function: Function, x: f64) -> Result<Num, MathError> {
    use Function as F;
    match function {
        F::Sqrt if x < 0.0 => Err(MathError::Domain(
            "cannot take the square root of a negative number",
        )),
        F::Ln | F::Log10 if x <= 0.0 => {
            Err(MathError::Domain("the logarithm needs a number above zero"))
        }
        F::Sin | F::Cos | F::Tan if !(-MAX_ANGLE..=MAX_ANGLE).contains(&x) => {
            Err(MathError::Domain("the angle is too large"))
        }
        F::Sqrt => finite(sqrt(x)),
        F::Sin => finite(sin_cos(x).0),
        F::Cos => finite(sin_cos(x).1),
        F::Tan => {
            let (s, c) = sin_cos(x);
            finite(s / c)
        }
        F::Ln => finite(ln(x)),
        F::Log10 => finite(log10(x)),
        F::Exp => finite(exp(x)),
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    /// Numbers of every size, signs mixed, the same on every run.
    fn samples(low: i32, high: i32, count: u32) -> impl Iterator<Item = f64> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        (0..count).map(move |_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let exponent = low + (seed % (high - low) as u64) as i32;
            let mantissa = 1.0 + (seed >> 12) as f64 / (1u64 << 52) as f64;
            let sign = if seed & 2048 == 0 { 1.0 } else { -1.0 };
            sign * mantissa * pow2(i64::from(exponent))
        })
    }

    #[track_caller]
    fn close(ours: f64, theirs: f64, x: f64) {
        if ours == theirs {
            return;
        }
        let error = ((ours - theirs) / theirs).abs();
        assert!(error < 1.0e-12, "at {x:e}: {ours:e} is not {theirs:e}");
    }

    #[test]
    fn against_the_host() {
        for x in samples(-30, 30, 200_000) {
            let p = x.abs();
            assert_eq!(sqrt(p).to_bits(), p.sqrt().to_bits(), "sqrt {p:e}");
            close(ln(p), p.ln(), p);
            close(log10(p), p.log10(), p);
            let (s, c) = sin_cos(x);
            close(s, x.sin(), x);
            close(c, x.cos(), x);
            assert_eq!(floor(x), x.floor());
            assert_eq!(round(x), x.round());
        }
        for x in samples(-30, 9, 100_000) {
            close(exp(x), x.exp(), x);
        }
        for x in samples(30, 49, 20_000) {
            let (s, c) = sin_cos(x);
            close(s, x.sin(), x);
            close(c, x.cos(), x);
        }
        for x in samples(-1000, 1000, 50_000) {
            let p = x.abs();
            assert_eq!(sqrt(p).to_bits(), p.sqrt().to_bits(), "sqrt {p:e}");
            close(ln(p), p.ln(), p);
        }
        let exponents = samples(-4, 6, 50_000);
        for (x, y) in samples(-12, 12, 50_000).zip(exponents) {
            let p = x.abs();
            close(powf(p, y), p.powf(y), p);
            close(powf(x, floor(y)), x.powf(y.floor()), x);
        }
        assert_eq!(sqrt(f64::from_bits(1)), f64::from_bits(1).sqrt());
        assert_eq!(ln(f64::from_bits(1)), f64::from_bits(1).ln());
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(ln(1.0), 0.0);
    }

    #[test]
    fn whole_arithmetic_is_checked() {
        use Arith::*;
        let int = |op, a, b| arith(op, Num::Int(a), Num::Int(b));
        assert_eq!(int(Add, i64::MAX, 1), Err(MathError::Overflow));
        assert_eq!(int(Sub, i64::MIN, 1), Err(MathError::Overflow));
        assert_eq!(int(Mul, i64::MAX, 2), Err(MathError::Overflow));
        assert_eq!(int(Div, i64::MIN, -1), Err(MathError::Overflow));
        assert_eq!(int(Div, 1, 0), Err(MathError::DivideByZero));
        assert_eq!(int(Div, 6, 3), Ok(Num::Int(2)));
        assert_eq!(int(Div, 7, 2), Ok(Num::Float(3.5)));
        assert_eq!(int(Mod, -7, 3), Ok(Num::Int(2)));
        assert_eq!(int(Mod, 7, -3), Ok(Num::Int(-2)));
        assert_eq!(int(Mod, i64::MIN, -1), Ok(Num::Int(0)));
        assert_eq!(neg(Num::Int(i64::MIN)), Err(MathError::Overflow));
        assert_eq!(power(Num::Int(2), Num::Int(62)), Ok(Num::Int(1 << 62)));
        assert_eq!(power(Num::Int(2), Num::Int(63)), Err(MathError::Overflow));
        assert_eq!(power(Num::Int(2), Num::Int(-2)), Ok(Num::Float(0.25)));
    }
}
