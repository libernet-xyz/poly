use crate::utils;
use anyhow::{Context, Result, anyhow};
use starkom_ff::{Field, ThreeAdicField};
use std::any::{Any, TypeId};
use std::collections::BTreeMap;
use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::{Mutex, OnceLock};

/// Builds the Lagrange basis polynomials returned by [`Polynomial::lagrange0_2`] and
/// [`Polynomial::lagrange0_3`].
///
/// Running time: O(N).
fn make_lagrange0<F: Field>(n: usize) -> Polynomial<F> {
    let mut coefficients = vec![F::ZERO; n + 1];
    coefficients[0] = -F::ONE;
    coefficients[n] = F::ONE;
    let zero = Polynomial { coefficients };
    let (quotient, remainder) = zero.horner(F::ONE);
    assert_eq!(remainder, F::ZERO);
    quotient * F::try_from(n).unwrap().invert_unwrap()
}

/// Moves every element of `data` to the index obtained by reversing the bits of its own, as
/// required by the 2-adic Fast Fourier Transform.
///
/// REQUIRES: the length of `data` must be a power of two.
///
/// Running time: O(N).
fn reverse_bits<T>(data: &mut [T]) {
    let n = data.len();
    assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros();
    for i in 0..n {
        let (j, _) = i.reverse_bits().overflowing_shr(usize::BITS - log_n);
        if i < j {
            data.swap(i, j);
        }
    }
}

/// Moves every element of `data` to the index obtained by reversing the trits of its own, as
/// required by the 3-adic Fast Fourier Transform.
///
/// REQUIRES: the length of `data` must be a power of three.
///
/// Running time: O(N*logN).
fn reverse_trits<T>(data: &mut [T]) {
    let n = data.len();
    assert!(utils::is_power_of_three(n));
    let log_n = utils::ilog3(n);
    for i in 0..n {
        let mut j = 0;
        let mut tmp = i;
        for _ in 0..log_n {
            j = j * 3 + tmp % 3;
            tmp /= 3;
        }
        if i < j {
            data.swap(i, j);
        }
    }
}

/// Computes the butterfly of the 3-adic Fast Fourier Transform, that is:
///
///   (
///     t0 + t1 + t2,
///     t0 + omega3 * t1 + omega3^2 * t2,
///     t0 + omega3^2 * t1 + omega3 * t2,
///   )
///
/// Since `omega3^2 = -1 - omega3`, the last two values are the same as:
///
///   t0 - t2 + omega3 * (t1 - t2)
///   t0 - t1 - omega3 * (t1 - t2)
///
/// so a single multiplication is enough.
///
/// REQUIRES: `omega3` must be a primitive cube root of unity.
fn butterfly3<F: Field>(t0: F, t1: F, t2: F, omega3: F) -> (F, F, F) {
    let t3 = omega3 * (t1 - t2);
    (t0 + t1 + t2, t0 - t2 + t3, t0 - t1 - t3)
}

/// A polynomial expressed as an array of scalar coefficients in ascending degree order (i.e. the
/// first coefficient is the constant term).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Polynomial<F: Field> {
    coefficients: Vec<F>,
}

impl<F: Field> Polynomial<F> {
    /// Constructs a polynomial with the provided coefficients, which must be in ascending degree
    /// order.
    pub fn with_coefficients(coefficients: Vec<F>) -> Self {
        Self { coefficients }
    }

    /// Returns a zero-degree polynomial that evaluates to `y` everywhere.
    pub fn constant(y: F) -> Self {
        Self {
            coefficients: vec![y],
        }
    }

    /// Constructs a polynomial that interpolates the given points using Lagrange interpolation.
    ///
    /// The points are specified as (x, y) pairs.
    ///
    /// Running time: O(N^2).
    pub fn interpolate(points: &[(F, F)]) -> Result<Self> {
        let k = points.len();
        let x = points.iter().map(|(x, _)| *x).collect::<Vec<F>>();
        let l = Self::from_roots(x.as_slice(), F::ONE).context("duplicate X-coordinates")?;
        let w = {
            let one = F::ONE;
            let mut weights = vec![one; k];
            for i in 0..k {
                for j in 0..k {
                    if i != j {
                        weights[i] *= x[i] - x[j];
                    }
                }
                weights[i] = weights[i]
                    .invert()
                    .into_option()
                    .context("duplicate X-coordinates")?;
            }
            weights
        };
        let mut result = Self {
            coefficients: Vec::with_capacity(points.len()),
        };
        for i in 0..k {
            let (basis, remainder) = l.horner(x[i]);
            assert_eq!(remainder, F::ZERO);
            let (_, y) = points[i];
            result += basis * w[i] * y;
        }
        Ok(result)
    }

    /// Interpolates a polynomial that has the given roots.
    ///
    /// This algorithm is roughly twice faster than simply calling [`Self::interpolate`] with 0 as
    /// the y coordinate of all points.
    ///
    /// NOTE: if the caller's protocol doesn't require a blinding factor it can be set to 1. Do NOT
    /// set it to 0, as that would nullify the whole polynomial.
    ///
    /// Running time: O(N^2).
    pub fn from_roots(roots: &[F], blinding_factor: F) -> Result<Self> {
        let mut roots = roots.to_vec();
        roots.sort();
        for i in 1..roots.len() {
            if roots[i] == roots[i - 1] {
                return Err(anyhow!("duplicate roots"));
            }
        }
        let n = roots.len() + 1;
        let mut coefficients = vec![F::ZERO; n];
        coefficients[0] = blinding_factor;
        for i in 1..n {
            for j in (0..i).rev() {
                let c = coefficients[j];
                coefficients[j + 1] -= c * roots[i - 1];
            }
        }
        coefficients.reverse();
        Ok(Self { coefficients })
    }

    /// Returns the number of coefficients, which is equal to the maximum degree plus 1.
    pub fn len(&self) -> usize {
        self.coefficients.len()
    }

    /// Returns the coefficients of the polynomial in ascending degree order.
    pub fn coefficients(&self) -> &[F] {
        self.coefficients.as_slice()
    }

    fn degree_bound_of(coefficients: &[F]) -> usize {
        for (i, &coefficient) in coefficients.iter().enumerate().rev() {
            if coefficient != F::ZERO {
                return i + 1;
            }
        }
        0
    }

    /// Returns the degree bound of the polynomial, ie. the smallest number `d` such that the degree
    /// is strcitly less than `d`.
    ///
    /// Equivalently: this function returns the degree plus one.
    ///
    /// Running time: O(N) due to the possibility that some of the trailing coefficients are zero.
    pub fn degree_bound(&self) -> usize {
        Self::degree_bound_of(self.coefficients.as_slice())
    }

    /// Removes any trailing null coefficients.
    ///
    /// After this call, [`Self::len()`] is guaranteed to reflect the actual degree bound of the
    /// polynomial:
    ///
    /// ```ignore
    /// assert_eq!(poly.trim().len(), poly.degree_bound());
    /// ```
    pub fn trim(mut self) -> Self {
        if let Some(i) = self
            .coefficients
            .iter()
            .rposition(|value| *value != F::ZERO)
        {
            self.coefficients.truncate(i + 1);
        } else {
            self.coefficients.clear();
        }
        self
    }

    /// Pads the polynomial with null coefficients until the degree bound is at least
    /// `degree_bound`.
    pub fn pad(mut self, min_degree_bound: usize) -> Self {
        if min_degree_bound > self.coefficients.len() {
            self.coefficients.resize(min_degree_bound, F::ZERO);
        }
        self
    }

    /// Extracts the array of coefficients from this polynomial.
    ///
    /// NOTE: the coefficients are in ascending degree order, i.e. the first returned element is the
    /// constant term.
    pub fn take(self) -> Vec<F> {
        return self.coefficients;
    }

    /// 2-adic Fast Fourier Transform.
    ///
    /// REQUIRES: the length of `data` must be a power of two less than or equal to N and `omega`
    /// must be an N-th root of unity, where `N = 2^(F::BaseField::S)`.
    ///
    /// NOTE: `omega` is defined over the base field for efficiency reasons: base-by-extension
    /// multiplications are generally faster than extension-by-extension multiplications. Note that
    /// an N-th root of unity in the base field is automatically one in `F`, since the embedding is
    /// a ring homomorphism; the real constraint is that the base field must have enough 2-adicity
    /// to accommodate the requested domain, ie. the 2-adicity of `F` itself is irrelevant here.
    ///
    /// Running time: O(N*logN).
    fn fft2(data: &mut [F], omega: F::BaseField) {
        let n = data.len();
        assert!(n.is_power_of_two());

        let log_n = n.trailing_zeros();
        assert!(log_n as usize <= F::BaseField::S);

        reverse_bits(data);

        // The exponents of the twiddle factors depend only on the size of the transform, which its
        // running time reveals anyway, so they're computed with variable-time exponentiations.
        let mut m = 1;
        for _ in 0..log_n {
            let step = m * 2;
            let wm = omega.pow_small_vartime(n / step);
            let mut w = F::BaseField::ONE;
            for k in 0..m {
                for j in (k..n).step_by(step) {
                    let t = w * data[j + m];
                    let u = data[j];
                    data[j] = u + t;
                    data[j + m] = u - t;
                }
                w *= wm;
            }
            m = step;
        }
    }

    /// Inverse 2-adic Fast Fourier Transform.
    ///
    /// See [`Self::fft2`] for more details.
    ///
    /// REQUIRES: the length of `data` must be a power of two less than or equal to N and `omega`
    /// must be an N-th root of unity, where `N = 2^(F::BaseField::S)`.
    ///
    /// Running time: O(N*logN).
    fn ifft2(data: &mut [F], omega: F::BaseField) {
        Self::fft2(data, omega.invert_unwrap());
        let n_inv = F::try_from(data.len()).unwrap().invert_unwrap();
        for v in data.iter_mut() {
            *v *= n_inv;
        }
    }

    /// Computes an N-th root of unity where N is a power of 2 less than or equal to
    /// `2^(F::BaseField::S)`.
    ///
    /// NOTE: the root of unity is defined over the base field for efficiency reasons:
    /// base-by-extension multiplications are generally faster than extension-by-extension
    /// multiplications. The order-N subgroup of an extension field coincides with that of its base
    /// field whenever N divides the order of the latter's multiplicative group, so this doesn't
    /// change the evaluation domain; it does however cap the domain size at `2^(F::BaseField::S)`
    /// rather than `2^(F::S)`.
    fn two_adic_root_of_unity(n: usize) -> F::BaseField {
        assert!(n.is_power_of_two());
        let k = n.trailing_zeros() as usize;
        let s = F::BaseField::S;
        assert!(k <= s);
        let exponent = 1u64 << (s - k);
        F::BaseField::ROOT_OF_UNITY.pow_u64_vartime(exponent)
    }

    /// Interpolates a polynomial that encodes an ordered list of values.
    ///
    /// The returned polynomial evaluates to the provided values at certain powers of
    /// [`F::ROOT_OF_UNITY`](`Field::ROOT_OF_UNITY`). The exact coordinates can be retrieved by
    /// calling [`Self::domain_element2`] with the index of the value to query and the size of the
    /// domain (i.e. `values.len()`).
    ///
    /// NOTE: this function is called `encode2` because it uses the two-adic evaluation domain. For
    /// the three-adic version see [`Self::encode3`] below.
    ///
    /// Under the hood we use the two-adic Inverse Fourier Transform algorithm ([`Self::ifft2`]),
    /// which requires the size of the list to be a power of two. If that's not the case, this
    /// function will automatically pad the provided list with zeros.
    ///
    /// Additionally, the provided list must not exceed the FFT capacity so it's required to have no
    /// more than `2^(F::BaseField::S)` elements.
    ///
    /// Running time: O(N*logN).
    pub fn encode2(mut values: Vec<F>) -> Self {
        assert!(!values.is_empty());
        let n = values.len().next_power_of_two();
        assert!(n.trailing_zeros() as usize <= F::BaseField::S);
        if n != values.len() {
            values.resize(n, F::ZERO);
        }
        let omega = Self::two_adic_root_of_unity(values.len());
        Self::ifft2(values.as_mut_slice(), omega);
        Polynomial {
            coefficients: values,
        }
        .trim()
    }

    /// Recovers the ordered list of values encoded by [`Self::encode2`].
    ///
    /// This is the inverse of [`Self::encode2`]: given a polynomial produced by `encode2(values)`,
    /// calling `decode2` returns a list equal to `values` (possibly padded with trailing zeros to
    /// the next power of two).
    ///
    /// Under the hood we use the two-adic Fast Fourier Transform algorithm ([`Self::fft2`]). The
    /// polynomial's coefficient list is zero-padded to the next power of two before the transform
    /// is applied.
    ///
    /// Running time: O(N*logN).
    pub fn decode2(self) -> Vec<F> {
        let mut data = self.coefficients;
        let n = data.len().next_power_of_two();
        if n != data.len() {
            data.resize(n, F::ZERO);
        }
        let omega = Self::two_adic_root_of_unity(n);
        Self::fft2(&mut data, omega);
        data
    }

    /// Multiplies two polynomials. Panics if the FFT capacity is exceeded -- that is, if the degree
    /// of the product is greater than or equal to `2^(F::BaseField::S)`.
    pub fn multiply(mut self, mut other: Self) -> Self {
        self = self.trim();
        other = other.trim();

        let mut lhs = self.coefficients;
        let mut rhs = other.coefficients;

        if lhs.is_empty() || rhs.is_empty() {
            return Polynomial {
                coefficients: vec![],
            };
        }
        if lhs.len() == 1 {
            return Polynomial { coefficients: rhs } * lhs[0];
        }
        if rhs.len() == 1 {
            return Polynomial { coefficients: lhs } * rhs[0];
        }

        let n = (lhs.len() + rhs.len() - 1).next_power_of_two();

        lhs.resize(n, F::ZERO);
        rhs.resize(n, F::ZERO);

        let omega = Self::two_adic_root_of_unity(n);
        Self::fft2(lhs.as_mut_slice(), omega);
        Self::fft2(rhs.as_mut_slice(), omega);

        for i in 0..n {
            lhs[i] *= rhs[i];
        }

        Self::ifft2(lhs.as_mut_slice(), omega);

        Polynomial { coefficients: lhs }.trim()
    }

    /// Multiplies an arbitrary number of polynomials together, returning an error if the FFT
    /// capacity is exceeded -- that is, if the degree bound of the product is greater than or equal
    /// to `2^(F::BaseField::S)`.
    pub fn multiply_batch<'a, I: IntoIterator<Item = &'a Self>>(polynomials: I) -> Self
    where
        I::IntoIter: Clone,
    {
        let iter = polynomials.into_iter();
        let n = {
            let (count, total) =
                iter.clone()
                    .fold((0usize, 0usize), |(count, total), polynomial| {
                        (count + 1, total + std::cmp::max(polynomial.len(), 1))
                    });
            (total - count + 1).next_power_of_two()
        };
        let mut data = vec![F::ONE; n];
        let omega = Self::two_adic_root_of_unity(n);
        for polynomial in iter {
            let m = polynomial.len();
            assert!(n >= m);
            let mut values = vec![F::ZERO; n];
            values[0..m].copy_from_slice(&polynomial.coefficients);
            Self::fft2(values.as_mut_slice(), omega);
            for i in 0..n {
                data[i] *= values[i];
            }
        }
        Self::ifft2(data.as_mut_slice(), omega);
        Polynomial { coefficients: data }.trim()
    }

    /// Multiplies two polynomials defined on the value domain, assuming the provided evaluations
    /// are defined on the same two-adic evaluation domain.
    ///
    /// REQUIRES: the LHS and RHS must have the same length `n` and it must be a power of two. The
    /// implied evaluation domain is the set of powers of an `n`-th root of unity.
    ///
    /// The returned polynomial is also on the value domain and can be switched to the coefficient
    /// domain by constructing a [`Polynomial`] object with [`Self::encode2`].
    pub fn multiply_values2(mut lhs: Vec<F>, mut rhs: Vec<F>) -> Vec<F> {
        let n = lhs.len();
        assert!(n.is_power_of_two());
        assert!(n.trailing_zeros() as usize + 1 <= F::BaseField::S);
        assert_eq!(rhs.len(), n);
        let omega = Self::two_adic_root_of_unity(n);
        Self::ifft2(&mut lhs, omega);
        Self::ifft2(&mut rhs, omega);
        let lhs_len = Self::degree_bound_of(lhs.as_slice());
        let rhs_len = Self::degree_bound_of(rhs.as_slice());
        let m = (lhs_len + rhs_len - 1).next_power_of_two();
        lhs.resize(m, F::ZERO);
        rhs.resize(m, F::ZERO);
        let omega = Self::two_adic_root_of_unity(m);
        Self::fft2(&mut lhs, omega);
        Self::fft2(&mut rhs, omega);
        for i in 0..m {
            lhs[i] *= rhs[i];
        }
        lhs
    }

    /// Divides this polynomial by (x - z) using Horner's method. Returns the quotient polynomial
    /// and the remainder scalar.
    ///
    /// Running time: O(N).
    pub fn horner(&self, z: F) -> (Self, F) {
        if self.coefficients.is_empty() {
            return (Polynomial::default(), F::ZERO);
        }
        let n = self.len() - 1;
        let mut coefficients = vec![F::ZERO; n];
        if n < 1 {
            return (Polynomial { coefficients }, self.coefficients[0]);
        }
        coefficients[n - 1] = self.coefficients[n];
        for i in (1..n).rev() {
            coefficients[i - 1] = self.coefficients[i] + z * coefficients[i];
        }
        let remainder = self.coefficients[0] + z * coefficients[0];
        (Polynomial { coefficients }, remainder)
    }

    /// Returns the X coordinate of the i-th element of a list encoded with [`Self::encode2`].
    ///
    /// The returned value is suitable for use with [`Self::evaluate`] to query the original value
    /// from the encoded list.
    ///
    /// `domain_size` is the length of the original list. It will be rounded up to the next power of
    /// two automatically.
    ///
    /// Running time: O(1).
    pub fn domain_element2(index: usize, domain_size: usize) -> F::BaseField {
        let omega = Self::two_adic_root_of_unity(domain_size.next_power_of_two());
        omega.pow_small(index)
    }

    /// Returns the X coordinate of the i-th point in the coset domain used by
    /// [`Self::shift_domain`].
    ///
    /// Equivalent to `F::BaseField::MULTIPLICATIVE_GENERATOR * domain_element2(index,
    /// domain_size)`.
    ///
    /// Running time: O(1).
    pub fn coset_element2(index: usize, domain_size: usize) -> F::BaseField {
        F::BaseField::MULTIPLICATIVE_GENERATOR * Self::domain_element2(index, domain_size)
    }

    /// Divides this polynomial by (x^n - 1), succeeding only if the remainder is 0. The polynomial
    /// wrapped in a successful result is the quotient Q such that Q(x) * (x^n - 1) equals this
    /// polynomial.
    ///
    /// Note that (x^n - 1) is a polynomial that evaluates to zero across an evaluation domain of
    /// size `n`, because the roots of it are the n-th roots of unity. We call this the "zero
    /// polynomial", hence the "divide by zero" terminology.
    ///
    /// REQUIRES: `n` must be strictly greater than 0.
    ///
    /// NOTE: this algorithm doesn't check that `n` is a power of 2 or 3 and will work with
    /// arbitrary values of `n`, but it's generally most useful when `n` is a power of 2 (for the
    /// two-adic evaluation domain) or 3 (for the three-adic one).
    ///
    /// Running time: O(N).
    pub fn divide_by_zero(self, n: usize) -> Result<Self> {
        assert!(n > 0);

        let mut data = self.take();
        if data.len() < n {
            data.resize(n, F::ZERO);
        }

        let degree = data.len() - n;
        let mut quotient = vec![F::ZERO; degree];

        for i in 0..degree {
            let c = -data[i];
            quotient[i] = c;
            data[i + n] -= c;
        }

        let remainder = &data[degree..];
        if remainder.iter().any(|c| *c != F::ZERO) {
            return Err(anyhow!("non-zero remainder in division by (x^n - 1)"));
        }

        if let Some(i) = quotient.iter().rposition(|c| *c != F::ZERO) {
            quotient.truncate(i + 1);
        }
        Ok(Polynomial {
            coefficients: quotient,
        })
    }

    /// Evaluates the polynomial at the specified X coordinate.
    ///
    /// Running time: O(N).
    ///
    /// NOTE: the returned value is the same as the remainder value returned by the [`Self::horner`]
    /// algorithm above. Even though the two algorithms have the same asymptotic running time, this
    /// one is faster because it doesn't allocate memory for the quotient polynomial.
    pub fn evaluate(&self, x: F) -> F {
        let mut y = F::ZERO;
        for coefficient in self.coefficients.iter().rev() {
            y = y * x + *coefficient;
        }
        y
    }

    /// Same as `evaluate(domain_element2(index, domain_size))`.
    ///
    /// Running time: O(N).
    pub fn evaluate_on_two_adic_domain(&self, index: usize, domain_size: usize) -> F {
        self.evaluate(Self::domain_element2(index, domain_size).into())
    }

    /// Same as `evaluate(coset_element2(index, domain_size))`.
    ///
    /// Running time: O(N).
    pub fn evaluate_on_two_adic_coset(&self, index: usize, domain_size: usize) -> F {
        self.evaluate(Self::coset_element2(index, domain_size).into())
    }

    /// Converts this polynomial `P(X)` to `P(shift * X)`, effectively shifting the evaluation
    /// domain.
    ///
    /// Running time: O(N).
    pub fn shift_domain_by(self, shift: F) -> Self {
        let mut coefficients = self.coefficients;
        let mut shift_pow = F::ONE;
        for c in coefficients.iter_mut() {
            *c *= shift_pow;
            shift_pow *= shift;
        }
        Self { coefficients }
    }

    /// Converts this polynomial `P(X)` to `P(g * X)`, where `g` is
    /// [`F::BaseField::MULTIPLICATIVE_GENERATOR`](`Field::MULTIPLICATIVE_GENERATOR`).
    ///
    /// The choice of the multiplicative generator prevents collisions between the old and new
    /// locations, so this shift can be used in FRI and similar algorithms to preserve secrecy of
    /// the values at the original locations while querying the polynomial on the shifted domain.
    ///
    /// NOTE: the shift is the generator of the *base* field, consistently with
    /// [`Self::coset_element2`], so that the shifted domain stays inside the base field.
    ///
    /// Running time: O(N).
    pub fn shift_domain(self) -> Self {
        self.shift_domain_by(F::BaseField::MULTIPLICATIVE_GENERATOR.into())
    }

    /// Computes a low-degree extension of the polynomial by evaluating it at `m` points, where `m`
    /// is a power of two strictly larger than the current degree bound.
    ///
    /// The returned vector is an array of `m` evaluations suitable for FRI and similar algorithms.
    ///
    /// REQUIRES: `m` must be a power of two strictly larger than `self.len()`, and no larger than
    /// `2^(F::BaseField::S)`.
    ///
    /// Running time: O(M*log(N)), with N being the degree bound of the polynomial.
    pub fn lde2(self, m: usize) -> Vec<F> {
        assert!(self.coefficients.len() < m);
        let extender = LowDegreeExtender2::<F>::new(self.degree_bound(), m, F::BaseField::ONE);
        let mut data = vec![F::ZERO; m];
        extender
            .extend_one(&self)
            .for_each(|(index, value)| data[index] = value);
        data
    }

    /// Folding algorithm used in FRI and similar algorithms.
    ///
    /// `alpha` is a verifier challenge, typically derived via Fiat-Shamir.
    pub fn fold2(self, alpha: F) -> Self {
        let coefficients = self.coefficients();
        let m = (coefficients.len() + 1) / 2;
        let new_coefficients = (0..m)
            .map(|i| {
                coefficients[2 * i]
                    + alpha * coefficients.get(2 * i + 1).copied().unwrap_or(F::ZERO)
            })
            .collect();
        Self::with_coefficients(new_coefficients)
    }

    /// Returns the Lagrange basis polynomial L0 that activates on the first point of the two-adic
    /// evaluation domain of size `n` and evaluates to 0 over the rest.
    ///
    /// In other words:
    ///
    ///   L0(1) = 1
    ///   L0(w^i) = 0 for all i such that 0 < i < n
    ///
    /// where `w` is an n-th root of unity.
    ///
    /// REQUIRES: `n` must be a power of 2 less than or equal to `2^(F::BaseField::S)`.
    ///
    /// These polynomials are used in the PLONK proving scheme. They're computed on first use and
    /// cached for the lifetime of the program.
    pub fn lagrange0_2(n: usize) -> &'static Self {
        assert!(n.is_power_of_two());
        let k = n.trailing_zeros() as usize;
        assert!(k <= F::BaseField::S);

        static CACHE: OnceLock<Mutex<BTreeMap<(TypeId, usize), &'static (dyn Any + Send + Sync)>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));

        let polynomial = {
            let mut map = cache.lock().unwrap();
            *map.entry((TypeId::of::<F>(), k)).or_insert_with(|| {
                Box::leak(Box::new(make_lagrange0::<F>(1 << k))) as &'static (dyn Any + Send + Sync)
            })
        };

        polynomial.downcast_ref::<Polynomial<F>>().unwrap()
    }
}

impl<F: ThreeAdicField> Polynomial<F> {
    /// 3-adic Fast Fourier Transform.
    ///
    /// REQUIRES: the length of `data` must be a power of three less than or equal to N and `omega`
    /// must be an N-th root of unity, where N = 3^(F::T).
    ///
    /// Running time: O(N*logN).
    fn fft3(data: &mut [F], omega: F) {
        let n = data.len();
        assert!(utils::is_power_of_three(n));

        let log_n = utils::ilog3(n);

        reverse_trits(data);

        // The exponents of the twiddle factors depend only on the size of the transform, which its
        // running time reveals anyway, so they're computed with variable-time exponentiations.
        let omega3 = omega.pow_small_vartime(n / 3);

        let mut m = 1;
        for _ in 0..log_n {
            let step = m * 3;
            let wm = omega.pow_small_vartime(n / step);
            let mut w = F::ONE;
            let mut w2 = F::ONE;
            for k in 0..m {
                for j in (k..n).step_by(step) {
                    (data[j], data[j + m], data[j + 2 * m]) =
                        butterfly3(data[j], w * data[j + m], w2 * data[j + 2 * m], omega3);
                }
                w *= wm;
                w2 = w * w;
            }
            m = step;
        }
    }

    /// Inverse 3-adic Fast Fourier Transform.
    ///
    /// REQUIRES: the length of `data` must be a power of three less than or equal to 3^(F::T), with
    /// `T` being the 3-adicity of the field `F` (supplied as `F::T`).
    ///
    /// Running time: O(N*logN).
    fn ifft3(data: &mut [F], omega: F) {
        Self::fft3(data, omega.invert_unwrap());
        let n_inv = F::try_from(data.len()).unwrap().invert_unwrap();
        for v in data.iter_mut() {
            *v *= n_inv;
        }
    }

    /// Computes an N-th root of unity where N is a power of 3 less than or equal to 3^(F::T).
    fn three_adic_root_of_unity(n: usize) -> F {
        assert!(utils::is_power_of_three(n));
        let k = utils::ilog3(n);
        assert!(k <= F::T);
        let exponent = 3u64.pow((F::T - k) as u32);
        F::THREE_ADIC_ROOT_OF_UNITY.pow_u64_vartime(exponent)
    }

    /// Interpolates a polynomial that encodes an ordered list of values.
    ///
    /// The returned polynomial evaluates to the provided values at certain powers of the
    /// `F::THREE_ADIC_ROOT_OF_UNITY`. The exact coordinates can be retrieved by calling
    /// [`Self::domain_element3`] with the index of the value to query and the size of the domain
    /// (i.e. `values.len()`).
    ///
    /// NOTE: this function is called `encode3` because it uses the three-adic evaluation domain.
    /// For the two-adic version see [`Self::encode2`] above.
    ///
    /// Under the hood we use the three-adic Inverse Fourier Transform algorithm ([`Self::ifft3`]),
    /// which requires the size of the list to be a power of three. If that's not the case, this
    /// function will automatically pad the provided list with zeros.
    ///
    /// Additionally, the provided list must not exceed the FFT capacity so it's required to have no
    /// more than 3^(F::T) elements.
    ///
    /// Running time: O(N*logN).
    pub fn encode3(mut values: Vec<F>) -> Self {
        assert!(!values.is_empty());
        let n = utils::next_power_of_three(values.len());
        assert!(utils::ilog3(n) <= F::T as usize);
        if n != values.len() {
            values.resize(n, F::ZERO);
        }
        let omega = Self::three_adic_root_of_unity(values.len());
        Self::ifft3(values.as_mut_slice(), omega);
        Polynomial {
            coefficients: values,
        }
        .trim()
    }

    /// Recovers the ordered list of values encoded by [`Self::encode3`].
    ///
    /// This is the inverse of [`Self::encode3`]: given a polynomial produced by `encode3(values)`,
    /// calling `decode3` returns a list equal to `values` (possibly padded with trailing zeros to
    /// the next power of three).
    ///
    /// Under the hood we use the three-adic Fast Fourier Transform algorithm ([`Self::fft3`]). The
    /// polynomial's coefficient list is zero-padded to the next power of three before the transform
    /// is applied.
    ///
    /// Running time: O(N*logN).
    pub fn decode3(self) -> Vec<F> {
        let mut data = self.coefficients;
        let n = utils::next_power_of_three(data.len());
        if n != data.len() {
            data.resize(n, F::ZERO);
        }
        let omega = Self::three_adic_root_of_unity(n);
        Self::fft3(&mut data, omega);
        data
    }

    /// Returns the X coordinate of the i-th element of a list encoded with [`Self::encode3`].
    ///
    /// The returned value is suitable for use with [`Self::evaluate`] to query the original value
    /// from the encoded list.
    ///
    /// `domain_size` is the length of the original list. It will be rounded up to the next power of
    /// three automatically.
    ///
    /// Running time: O(1).
    pub fn domain_element3(index: usize, domain_size: usize) -> F {
        let omega = Self::three_adic_root_of_unity(utils::next_power_of_three(domain_size));
        omega.pow_small(index)
    }

    /// Returns the X coordinate of the i-th point in the coset domain used by
    /// [`Self::shift_domain`].
    ///
    /// Equivalent to `F::MULTIPLICATIVE_GENERATOR * domain_element3(index, domain_size)`.
    ///
    /// Running time: O(1).
    pub fn coset_element3(index: usize, domain_size: usize) -> F {
        F::MULTIPLICATIVE_GENERATOR * Self::domain_element3(index, domain_size)
    }

    /// Same as `evaluate(domain_element3(index, domain_size))`.
    ///
    /// Running time: O(N).
    pub fn evaluate_on_three_adic_domain(&self, index: usize, domain_size: usize) -> F {
        self.evaluate(Self::domain_element3(index, domain_size))
    }

    /// Same as `evaluate(coset_element3(index, domain_size))`.
    ///
    /// Running time: O(N).
    pub fn evaluate_on_three_adic_coset(&self, index: usize, domain_size: usize) -> F {
        self.evaluate(Self::coset_element3(index, domain_size))
    }

    /// Computes a low-degree extension of the polynomial by evaluating it at `m` points, where `m`
    /// is a power of three strictly larger than the current degree bound.
    ///
    /// The returned vector is an array of `m` evaluations suitable for (ternary) FRI and similar
    /// algorithms.
    ///
    /// REQUIRES: `m` must be a power of three strictly larger than `self.len()`, and no larger than
    /// `3^(F::T)`.
    ///
    /// Running time: O(M*log(N)), with N being the degree bound of the polynomial.
    pub fn lde3(self, m: usize) -> Vec<F> {
        assert!(self.coefficients.len() < m);
        let extender = LowDegreeExtender3::<F>::new(self.degree_bound(), m, F::ONE);
        let mut data = vec![F::ZERO; m];
        extender
            .extend_one(&self)
            .for_each(|(index, value)| data[index] = value);
        data
    }

    /// Folding algorithm used in three-adic FRI and similar algorithms.
    ///
    /// `alpha` is a verifier challenge, typically derived via Fiat-Shamir.
    pub fn fold3(self, alpha: F) -> Self {
        let coefficients = self.coefficients();
        let m = (coefficients.len() + 2) / 3;
        let alpha_square = alpha * alpha;
        let new_coefficients = (0..m)
            .map(|i| {
                coefficients[3 * i]
                    + alpha * coefficients.get(3 * i + 1).copied().unwrap_or(F::ZERO)
                    + alpha_square * coefficients.get(3 * i + 2).copied().unwrap_or(F::ZERO)
            })
            .collect();
        Self::with_coefficients(new_coefficients)
    }

    /// Multiplies two polynomials defined on the value domain, assuming the provided evaluations
    /// are defined on the same three-adic evaluation domain for both.
    ///
    /// REQUIRES: the LHS and RHS must have the same length `n` and it must be a power of three.
    /// The implied evaluation domain is the set of powers of an `n`-th root of unity.
    ///
    /// The returned polynomial is also on the value domain and can be switched to the coefficient
    /// domain by constructing a [`Polynomial`] object on it (see [`Self::encode3`]).
    pub fn multiply_values3(mut lhs: Vec<F>, mut rhs: Vec<F>) -> Vec<F> {
        let n = lhs.len();
        assert!(utils::is_power_of_three(n));
        assert!(utils::ilog3(n) + 1 <= F::T);
        assert_eq!(rhs.len(), n);
        let omega = Self::three_adic_root_of_unity(n);
        Self::ifft3(&mut lhs, omega);
        Self::ifft3(&mut rhs, omega);
        let lhs_len = Self::degree_bound_of(lhs.as_slice());
        let rhs_len = Self::degree_bound_of(rhs.as_slice());
        let m = utils::next_power_of_three(lhs_len + rhs_len - 1);
        lhs.resize(m, F::ZERO);
        rhs.resize(m, F::ZERO);
        let omega = Self::three_adic_root_of_unity(m);
        Self::fft3(&mut lhs, omega);
        Self::fft3(&mut rhs, omega);
        for i in 0..m {
            lhs[i] *= rhs[i];
        }
        lhs
    }

    /// Returns the Lagrange basis polynomial L0 that activates on the first point of the three-adic
    /// evaluation domain of size `n` and evaluates to 0 over the rest.
    ///
    /// In other words:
    ///
    ///   L0(1) = 1
    ///   L0(w^i) = 0 for all i such that 0 < i < n
    ///
    /// where `w` is an n-th root of unity.
    ///
    /// REQUIRES: `n` must be a power of 3 less than or equal to `3^(F::T)`.
    ///
    /// These polynomials are used in the PLONK proving scheme running over BlueSky. They're
    /// computed on first use and cached for the lifetime of the program.
    pub fn lagrange0_3(n: usize) -> &'static Self {
        assert!(utils::is_power_of_three(n));
        let k = utils::ilog3(n);
        assert!(k <= (F::T as usize));

        static CACHE: OnceLock<Mutex<BTreeMap<(TypeId, usize), &'static (dyn Any + Send + Sync)>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));

        let polynomial = {
            let mut map = cache.lock().unwrap();
            *map.entry((TypeId::of::<F>(), k)).or_insert_with(|| {
                Box::leak(Box::new(make_lagrange0::<F>(3usize.pow(k as u32))))
                    as &'static (dyn Any + Send + Sync)
            })
        };

        polynomial.downcast_ref::<Polynomial<F>>().unwrap()
    }
}

impl<F: Field> Neg for Polynomial<F> {
    type Output = Self;

    fn neg(mut self) -> Self::Output {
        for coefficient in &mut self.coefficients {
            *coefficient = -*coefficient;
        }
        self
    }
}

impl<F: Field> Add<Polynomial<F>> for Polynomial<F> {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self::Output {
        let len = rhs.len();
        if len > self.len() {
            return rhs + self;
        }
        for i in 0..len {
            self.coefficients[i] += rhs.coefficients[i];
        }
        self
    }
}

impl<F: Field> Add<&Polynomial<F>> for Polynomial<F> {
    type Output = Self;

    fn add(mut self, rhs: &Self) -> Self::Output {
        let len = rhs.len();
        if len > self.len() {
            self.coefficients.resize(len, F::ZERO);
        }
        for i in 0..len {
            self.coefficients[i] += rhs.coefficients[i];
        }
        self
    }
}

impl<F: Field> AddAssign<Polynomial<F>> for Polynomial<F> {
    fn add_assign(&mut self, mut rhs: Self) {
        if rhs.len() > self.len() {
            for i in 0..self.len() {
                rhs.coefficients[i] += self.coefficients[i];
            }
            self.coefficients = rhs.coefficients;
        } else {
            for i in 0..rhs.len() {
                self.coefficients[i] += rhs.coefficients[i];
            }
        }
    }
}

impl<F: Field> AddAssign<&Polynomial<F>> for Polynomial<F> {
    fn add_assign(&mut self, rhs: &Self) {
        let len = rhs.len();
        if len > self.len() {
            self.coefficients.resize(len, F::ZERO);
        }
        for i in 0..len {
            self.coefficients[i] += rhs.coefficients[i];
        }
    }
}

impl<F: Field> Add<F> for Polynomial<F> {
    type Output = Self;

    fn add(mut self, rhs: F) -> Self::Output {
        if self.coefficients.is_empty() {
            self.coefficients.push(rhs);
        } else {
            self.coefficients[0] += rhs;
        }
        self
    }
}

impl<F: Field> AddAssign<F> for Polynomial<F> {
    fn add_assign(&mut self, rhs: F) {
        if self.coefficients.is_empty() {
            self.coefficients.push(rhs);
        } else {
            self.coefficients[0] += rhs;
        }
    }
}

impl<F: Field> Sub<Polynomial<F>> for Polynomial<F> {
    type Output = Self;

    fn sub(mut self, rhs: Self) -> Self::Output {
        if rhs.len() > self.len() {
            return -(rhs - self);
        }
        for i in 0..rhs.len() {
            self.coefficients[i] -= rhs.coefficients[i];
        }
        self
    }
}

impl<F: Field> Sub<&Polynomial<F>> for Polynomial<F> {
    type Output = Self;

    fn sub(mut self, rhs: &Self) -> Self::Output {
        let len = rhs.len();
        if len > self.len() {
            self.coefficients.resize(len, F::ZERO);
        }
        for i in 0..len {
            self.coefficients[i] -= rhs.coefficients[i];
        }
        self
    }
}

impl<F: Field> SubAssign<Polynomial<F>> for Polynomial<F> {
    fn sub_assign(&mut self, mut rhs: Self) {
        if rhs.len() > self.len() {
            for i in 0..self.len() {
                rhs.coefficients[i] -= self.coefficients[i];
            }
            self.coefficients = rhs.coefficients;
            for i in 0..self.len() {
                self.coefficients[i] = -self.coefficients[i];
            }
        } else {
            for i in 0..rhs.len() {
                self.coefficients[i] -= rhs.coefficients[i];
            }
        }
    }
}

impl<F: Field> SubAssign<&Polynomial<F>> for Polynomial<F> {
    fn sub_assign(&mut self, rhs: &Self) {
        let len = rhs.len();
        if len > self.len() {
            self.coefficients.resize(len, F::ZERO);
        }
        for i in 0..len {
            self.coefficients[i] -= rhs.coefficients[i];
        }
    }
}

impl<F: Field> Sub<F> for Polynomial<F> {
    type Output = Self;

    fn sub(mut self, rhs: F) -> Self::Output {
        if self.coefficients.is_empty() {
            self.coefficients.push(-rhs);
        } else {
            self.coefficients[0] -= rhs;
        }
        self
    }
}

impl<F: Field> SubAssign<F> for Polynomial<F> {
    fn sub_assign(&mut self, rhs: F) {
        if self.coefficients.is_empty() {
            self.coefficients.push(-rhs);
        } else {
            self.coefficients[0] -= rhs;
        }
    }
}

impl<F: Field> Mul<F> for Polynomial<F> {
    type Output = Self;

    fn mul(mut self, rhs: F) -> Self::Output {
        for i in 0..self.len() {
            self.coefficients[i] *= rhs;
        }
        self
    }
}

impl<F: Field> MulAssign<F> for Polynomial<F> {
    fn mul_assign(&mut self, rhs: F) {
        for i in 0..self.len() {
            self.coefficients[i] *= rhs;
        }
    }
}

impl<F: Field> Mul<Polynomial<F>> for Polynomial<F> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        self.multiply(rhs)
    }
}

impl<F: Field> Mul<&Polynomial<F>> for Polynomial<F> {
    type Output = Self;

    fn mul(self, rhs: &Self) -> Self::Output {
        self.multiply(rhs.clone())
    }
}

impl<F: Field> MulAssign<Polynomial<F>> for Polynomial<F> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = std::mem::take(self).multiply(rhs);
    }
}

impl<F: Field> MulAssign<&Polynomial<F>> for Polynomial<F> {
    fn mul_assign(&mut self, rhs: &Self) {
        *self = std::mem::take(self).multiply(rhs.clone());
    }
}

impl<F: Field> Sum<Polynomial<F>> for Polynomial<F> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Polynomial::default(), |a, b| a + b)
    }
}

impl<'a, F: Field> Sum<&'a Polynomial<F>> for Polynomial<F> {
    fn sum<I: Iterator<Item = &'a Polynomial<F>>>(iter: I) -> Self {
        iter.fold(Polynomial::default(), |a, b| a + b)
    }
}

impl<F: Field> Product<Polynomial<F>> for Polynomial<F> {
    fn product<I: Iterator<Item = Polynomial<F>>>(iter: I) -> Self {
        let polynomials = iter.collect::<Vec<_>>();
        Polynomial::multiply_batch(polynomials.iter())
    }
}

impl<'a, F: Field> Product<&'a Polynomial<F>> for Polynomial<F> {
    fn product<I: Iterator<Item = &'a Polynomial<F>>>(iter: I) -> Self {
        let polynomials = iter.collect::<Vec<_>>();
        Polynomial::multiply_batch(polynomials)
    }
}

/// Computes low-degree extensions of batches of polynomials over a two-adic evaluation domain.
///
/// The i-th point of the evaluation domain is `shift * domain_element2(i, domain_size)`.
///
/// The extension of a polynomial `p` is the same as `p.shift_domain_by(shift).lde2(domain_size)`,
/// but this struct can extend many polynomials at once, which is faster than extending them one by
/// one, and it doesn't require keeping all the evaluations in memory.
///
/// Rather than running a Fast Fourier Transform as large as the domain, most of whose input would
/// be zeros, the domain is split into smaller cosets of size M, with M being the degree bound of
/// the polynomials rounded up to the next power of 2. Evaluating a polynomial over one of them
/// takes a single transform of size M. All polynomials use the same twiddle factors, which are
/// computed only once for every coset.
///
/// The same extender can be used for any number of batches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowDegreeExtender2<F: Field> {
    /// The number of points of the evaluation domain, a power of 2.
    domain_size: usize,

    /// The shift of the evaluation domain, ie. its first point.
    shift: F::BaseField,

    /// The size M of the cosets, a power of 2.
    coset_size: usize,

    /// The twiddle factors of all layers of an unshifted transform of size M, from the first to the
    /// last.
    ///
    /// The layer merging pairs of blocks of size `m` into blocks of size `2*m` uses the first `m`
    /// powers of a root of unity of order `2*m`, which are stored at indices `m-1` to `2*m-2`. So
    /// there are M-1 twiddle factors in total.
    twiddles: Vec<F::BaseField>,
}

impl<F: Field> LowDegreeExtender2<F> {
    /// Constructs an extender for polynomials with at most `degree_bound` coefficients, evaluating
    /// them at `domain_size` points. Use a `shift` of 1 for an unshifted evaluation domain.
    ///
    /// REQUIRES: `domain_size` must be a power of two greater than or equal to `degree_bound` and
    /// less than or equal to `2^(F::BaseField::S)`, and `shift` must not be zero.
    ///
    /// Running time: O(M), with M being `degree_bound` rounded up to the next power of 2.
    pub fn new(degree_bound: usize, domain_size: usize, shift: F::BaseField) -> Self {
        assert!(domain_size.is_power_of_two());
        assert!(domain_size.trailing_zeros() as usize <= F::BaseField::S);
        assert!(degree_bound <= domain_size);
        assert_ne!(shift, F::BaseField::ZERO);
        let coset_size = degree_bound.next_power_of_two();
        let mut twiddles = Vec::with_capacity(coset_size - 1);
        let mut m = 1;
        while m < coset_size {
            let wm = Polynomial::<F>::two_adic_root_of_unity(m * 2);
            let mut w = F::BaseField::ONE;
            for _ in 0..m {
                twiddles.push(w);
                w *= wm;
            }
            m *= 2;
        }
        Self {
            domain_size,
            shift,
            coset_size,
            twiddles,
        }
    }

    /// Returns the number of points of the evaluation domain (always a power of 2).
    pub fn domain_size(&self) -> usize {
        self.domain_size
    }

    /// Same as [`Polynomial::fft2`], but uses the provided twiddle factors, which must be laid out
    /// like [`Self::twiddles`].
    ///
    /// With the twiddle factors of a coset (see [`Self::shifted_twiddles`]), this function
    /// evaluates the polynomial over that coset.
    ///
    /// REQUIRES: the length of `data` must be equal to the coset size.
    ///
    /// Running time: O(M*logM).
    fn fft(&self, data: &mut [F], twiddles: &[F::BaseField]) {
        assert_eq!(data.len(), self.coset_size);

        reverse_bits(data);

        let mut m = 1;
        while m < self.coset_size {
            let step = m * 2;
            let twiddles = &twiddles[(m - 1)..(step - 1)];
            for block in data.chunks_exact_mut(step) {
                let (lower, upper) = block.split_at_mut(m);
                for ((x, y), &w) in lower.iter_mut().zip(upper).zip(twiddles) {
                    let t = w * *y;
                    let u = *x;
                    *x = u + t;
                    *y = u - t;
                }
            }
            m = step;
        }
    }

    /// Returns the number of cosets of size M the evaluation domain is split into.
    ///
    /// The i-th coset is made of all the points whose index is congruent to `i` modulo this number.
    fn num_cosets(&self) -> usize {
        self.domain_size / self.coset_size
    }

    /// Returns an iterator yielding the twiddle factors of every coset, in order.
    ///
    /// The transform is based on the identity `P(x) = E(x^2) + x * O(x^2)`, where the twiddle
    /// factor is `x`. The points of a coset are those of the unshifted domain multiplied by the
    /// shift `s` of the coset, so we need to multiply the twiddle factors of the last layer by `s`,
    /// those of the previous layer, which works on the points `x^2`, by `s^2`, and so on.
    ///
    /// That's more efficient than multiplying the coefficients by the powers of `s`, because all
    /// polynomials share the twiddle factors.
    fn shifted_twiddles(&self) -> impl Iterator<Item = Vec<F::BaseField>> {
        let omega = Polynomial::<F>::two_adic_root_of_unity(self.domain_size);
        let mut shift = self.shift;
        (0..self.num_cosets()).map(move |_| {
            let mut twiddles = self.twiddles.clone();
            let mut layer_shift = shift;
            let mut m = self.coset_size / 2;
            while m > 0 {
                for w in &mut twiddles[(m - 1)..(m * 2 - 1)] {
                    *w *= layer_shift;
                }
                layer_shift = layer_shift.square();
                m /= 2;
            }
            shift *= omega;
            twiddles
        })
    }

    /// Returns the coefficients of `polynomial` without trailing zeros, checking that they're no
    /// more than M.
    fn coefficients<'a>(&self, polynomial: &'a Polynomial<F>) -> &'a [F] {
        let coefficients = &polynomial.coefficients[..polynomial.degree_bound()];
        assert!(coefficients.len() <= self.coset_size);
        coefficients
    }

    /// Evaluates a polynomial over a coset, given the twiddle factors of the latter.
    ///
    /// Running time: O(M*logM).
    fn evaluate_on_coset(&self, coefficients: &[F], twiddles: &[F::BaseField]) -> Vec<F> {
        let mut data = Vec::with_capacity(self.coset_size);
        data.extend_from_slice(coefficients);
        data.resize(self.coset_size, F::ZERO);
        self.fft(&mut data, twiddles);
        data
    }

    /// Evaluates `polynomials` over the whole evaluation domain.
    ///
    /// The returned iterator yields every point of the domain exactly once, as its index and the
    /// evaluations of all `polynomials` at that point, in the same order as `polynomials`.
    ///
    /// NOTE: the points are NOT yielded in ascending index order. The evaluations are computed
    /// lazily, one coset at a time, so only M evaluations of every polynomial are kept in memory.
    ///
    /// REQUIRES: the [`degree_bound`](`Polynomial::degree_bound`) of every polynomial must be less
    /// than or equal to the one the extender was constructed with, rounded up to the next power of
    /// 2.
    ///
    /// Running time: O(N*logM) for every polynomial, with N being the domain size.
    pub fn extend(&self, polynomials: &[Polynomial<F>]) -> impl Iterator<Item = (usize, Vec<F>)> {
        let coefficients: Vec<&[F]> = polynomials
            .iter()
            .map(|polynomial| self.coefficients(polynomial))
            .collect();
        let num_cosets = self.num_cosets();
        self.shifted_twiddles()
            .enumerate()
            .flat_map(move |(coset, twiddles)| {
                let evaluations: Vec<Vec<F>> = coefficients
                    .iter()
                    .map(|coefficients| self.evaluate_on_coset(coefficients, &twiddles))
                    .collect();
                (0..self.coset_size).map(move |i| {
                    let values = evaluations.iter().map(|values| values[i]).collect();
                    (coset + i * num_cosets, values)
                })
            })
    }

    /// Evaluates a single polynomial over the whole evaluation domain.
    ///
    /// Same as [`Self::extend`] with a single polynomial, including the order of the points, but
    /// more efficient because it doesn't allocate a vector for every point.
    ///
    /// Running time: O(N*logM), with N being the domain size.
    pub fn extend_one(&self, polynomial: &Polynomial<F>) -> impl Iterator<Item = (usize, F)> {
        let coefficients = self.coefficients(polynomial);
        let num_cosets = self.num_cosets();
        self.shifted_twiddles()
            .enumerate()
            .flat_map(move |(coset, twiddles)| {
                self.evaluate_on_coset(coefficients, &twiddles)
                    .into_iter()
                    .enumerate()
                    .map(move |(i, value)| (coset + i * num_cosets, value))
            })
    }
}

/// Computes low-degree extensions of batches of polynomials over a three-adic evaluation domain.
///
/// This is the ternary version of [`LowDegreeExtender2`]. The i-th point of the evaluation domain
/// is `shift * domain_element3(i, domain_size)`.
///
/// The domain is split into cosets of size M, with M being the degree bound of the polynomials
/// rounded up to the next power of 3.
///
/// The same extender can be used for any number of batches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowDegreeExtender3<F: ThreeAdicField> {
    /// The number of points of the evaluation domain, a power of 3.
    domain_size: usize,

    /// The shift of the evaluation domain, ie. its first point.
    shift: F,

    /// The size M of the cosets, a power of 3.
    coset_size: usize,

    /// The primitive cube root of unity used by the butterflies of all layers.
    omega3: F,

    /// The twiddle factors of all layers of an unshifted transform of size M, from the first to the
    /// last.
    ///
    /// The layer merging triples of blocks of size `m` into blocks of size `3*m` uses the first `m`
    /// powers of a root of unity of order `3*m`, along with their squares. Every element is a pair
    /// made of a power and its square, and the `m` pairs of the layer are stored at indices
    /// `(m-1)/2` to `(3*m-3)/2`. So there are (M-1)/2 pairs in total.
    twiddles: Vec<(F, F)>,
}

impl<F: ThreeAdicField> LowDegreeExtender3<F> {
    /// Constructs an extender for polynomials with at most `degree_bound` coefficients, evaluating
    /// them at `domain_size` points. Use a `shift` of 1 for an unshifted evaluation domain.
    ///
    /// REQUIRES: `domain_size` must be a power of three greater than or equal to `degree_bound` and
    /// less than or equal to `3^(F::T)`, and `shift` must not be zero.
    ///
    /// Running time: O(M), with M being `degree_bound` rounded up to the next power of 3.
    pub fn new(degree_bound: usize, domain_size: usize, shift: F) -> Self {
        assert!(utils::is_power_of_three(domain_size));
        assert!(utils::ilog3(domain_size) <= F::T);
        assert!(degree_bound <= domain_size);
        assert_ne!(shift, F::ZERO);
        let coset_size = utils::next_power_of_three(degree_bound);
        let mut twiddles = Vec::with_capacity((coset_size - 1) / 2);
        let mut m = 1;
        while m < coset_size {
            let wm = Polynomial::<F>::three_adic_root_of_unity(m * 3);
            let mut w = F::ONE;
            for _ in 0..m {
                twiddles.push((w, w.square()));
                w *= wm;
            }
            m *= 3;
        }
        Self {
            domain_size,
            shift,
            coset_size,
            omega3: Polynomial::<F>::three_adic_root_of_unity(3),
            twiddles,
        }
    }

    /// Returns the number of points of the evaluation domain (always a power of 3).
    pub fn domain_size(&self) -> usize {
        self.domain_size
    }

    /// Same as [`Polynomial::fft3`], but uses the provided twiddle factors, which must be laid out
    /// like [`Self::twiddles`].
    ///
    /// With the twiddle factors of a coset (see [`Self::shifted_twiddles`]), this function
    /// evaluates the polynomial over that coset.
    ///
    /// REQUIRES: the length of `data` must be equal to the coset size.
    ///
    /// Running time: O(M*logM).
    fn fft(&self, data: &mut [F], twiddles: &[(F, F)]) {
        assert_eq!(data.len(), self.coset_size);

        reverse_trits(data);

        let mut m = 1;
        while m < self.coset_size {
            let step = m * 3;
            let twiddles = &twiddles[((m - 1) / 2)..((step - 1) / 2)];
            for block in data.chunks_exact_mut(step) {
                let (lower, rest) = block.split_at_mut(m);
                let (middle, upper) = rest.split_at_mut(m);
                for (((x, y), z), &(w, w2)) in lower.iter_mut().zip(middle).zip(upper).zip(twiddles)
                {
                    (*x, *y, *z) = butterfly3(*x, w * *y, w2 * *z, self.omega3);
                }
            }
            m = step;
        }
    }

    /// Returns the number of cosets of size M the evaluation domain is split into.
    ///
    /// The i-th coset is made of all the points whose index is congruent to `i` modulo this number.
    fn num_cosets(&self) -> usize {
        self.domain_size / self.coset_size
    }

    /// Returns an iterator yielding the twiddle factors of every coset, in order.
    ///
    /// This works like [`LowDegreeExtender2::shifted_twiddles`], but the transform is based on the
    /// identity `P(x) = A(x^3) + x * B(x^3) + x^2 * C(x^3)`. So the twiddle factors of the last
    /// layer must be multiplied by the shift `s` of the coset and their squares by `s^2`, and `s`
    /// must be cubed to get the shift of the previous layer.
    fn shifted_twiddles(&self) -> impl Iterator<Item = Vec<(F, F)>> {
        let omega = Polynomial::<F>::three_adic_root_of_unity(self.domain_size);
        let mut shift = self.shift;
        (0..self.num_cosets()).map(move |_| {
            let mut twiddles = self.twiddles.clone();
            let mut layer_shift = shift;
            let mut m = self.coset_size / 3;
            while m > 0 {
                let layer_shift_square = layer_shift.square();
                for (w, w2) in &mut twiddles[((m - 1) / 2)..((m * 3 - 1) / 2)] {
                    *w *= layer_shift;
                    *w2 *= layer_shift_square;
                }
                layer_shift *= layer_shift_square;
                m /= 3;
            }
            shift *= omega;
            twiddles
        })
    }

    /// Returns the coefficients of `polynomial` without trailing zeros, checking that they're no
    /// more than M.
    fn coefficients<'a>(&self, polynomial: &'a Polynomial<F>) -> &'a [F] {
        let coefficients = &polynomial.coefficients[..polynomial.degree_bound()];
        assert!(coefficients.len() <= self.coset_size);
        coefficients
    }

    /// Evaluates a polynomial over a coset, given the twiddle factors of the latter.
    ///
    /// Running time: O(M*logM).
    fn evaluate_on_coset(&self, coefficients: &[F], twiddles: &[(F, F)]) -> Vec<F> {
        let mut data = Vec::with_capacity(self.coset_size);
        data.extend_from_slice(coefficients);
        data.resize(self.coset_size, F::ZERO);
        self.fft(&mut data, twiddles);
        data
    }

    /// Evaluates `polynomials` over the whole evaluation domain.
    ///
    /// The returned iterator yields every point of the domain exactly once, as its index and the
    /// evaluations of all `polynomials` at that point, in the same order as `polynomials`.
    ///
    /// NOTE: the points are NOT yielded in ascending index order. The evaluations are computed
    /// lazily, one coset at a time, so only M evaluations of every polynomial are kept in memory.
    ///
    /// REQUIRES: the [`degree_bound`](`Polynomial::degree_bound`) of every polynomial must be less
    /// than or equal to the one the extender was constructed with, rounded up to the next power of
    /// 3.
    ///
    /// Running time: O(N*logM) for every polynomial, with N being the domain size.
    pub fn extend(&self, polynomials: &[Polynomial<F>]) -> impl Iterator<Item = (usize, Vec<F>)> {
        let coefficients: Vec<&[F]> = polynomials
            .iter()
            .map(|polynomial| self.coefficients(polynomial))
            .collect();
        let num_cosets = self.num_cosets();
        self.shifted_twiddles()
            .enumerate()
            .flat_map(move |(coset, twiddles)| {
                let evaluations: Vec<Vec<F>> = coefficients
                    .iter()
                    .map(|coefficients| self.evaluate_on_coset(coefficients, &twiddles))
                    .collect();
                (0..self.coset_size).map(move |i| {
                    let values = evaluations.iter().map(|values| values[i]).collect();
                    (coset + i * num_cosets, values)
                })
            })
    }

    /// Evaluates a single polynomial over the whole evaluation domain.
    ///
    /// Same as [`Self::extend`] with a single polynomial, including the order of the points, but
    /// more efficient because it doesn't allocate a vector for every point.
    ///
    /// Running time: O(N*logM), with N being the domain size.
    pub fn extend_one(&self, polynomial: &Polynomial<F>) -> impl Iterator<Item = (usize, F)> {
        let coefficients = self.coefficients(polynomial);
        let num_cosets = self.num_cosets();
        self.shifted_twiddles()
            .enumerate()
            .flat_map(move |(coset, twiddles)| {
                self.evaluate_on_coset(coefficients, &twiddles)
                    .into_iter()
                    .enumerate()
                    .map(move |(i, value)| (coset + i * num_cosets, value))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use starkom_bluesky::Scalar as BS;
    use starkom_ff::Field;
    use starkom_goldilocks::{GL, GL4};

    #[inline]
    const fn bs(value: u64) -> BS {
        BS::from_const(value)
    }

    #[inline]
    const fn gl4(value: u64) -> GL4 {
        GL4::from_const(value)
    }

    fn from_roots(roots: &[GL4]) -> Polynomial<GL4> {
        Polynomial::from_roots(roots, GL4::random_default()).unwrap()
    }

    #[test]
    fn test_constant() {
        let p = Polynomial::<GL4>::constant(gl4(42));
        assert_eq!(p.evaluate(gl4(12)), gl4(42));
        assert_eq!(p.evaluate(gl4(34)), gl4(42));
        assert_eq!(p.evaluate(gl4(42)), gl4(42));
    }

    #[test]
    fn test_zero() {
        let p = Polynomial::<GL4>::with_coefficients(vec![]);
        assert_eq!(p, Polynomial::default());
        assert_eq!(p.len(), 0);
        assert_eq!(p.degree_bound(), 0);
        assert_eq!(p.evaluate(gl4(42)), gl4(0));
    }

    #[test]
    fn test_with_coefficients() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(12), gl4(34), gl4(56)]);
        assert_eq!(p.len(), 3);
        assert_eq!(p.degree_bound(), 3);
        assert_eq!(p.take(), vec![gl4(12), gl4(34), gl4(56)]);
    }

    #[test]
    fn test_low_degree() {
        let p =
            Polynomial::<GL4>::with_coefficients(vec![gl4(12), gl4(34), gl4(56), gl4(0), gl4(0)]);
        assert_eq!(p.len(), 5);
        assert_eq!(p.degree_bound(), 3);
    }

    #[test]
    fn test_skip_degree() {
        let p =
            Polynomial::<GL4>::with_coefficients(vec![gl4(0), gl4(0), gl4(12), gl4(34), gl4(56)]);
        assert_eq!(p.len(), 5);
        assert_eq!(p.degree_bound(), 5);
    }

    #[test]
    fn test_trim_degree() {
        let mut p =
            Polynomial::<GL4>::with_coefficients(vec![gl4(12), gl4(34), gl4(56), gl4(0), gl4(0)]);
        p = p.trim();
        assert_eq!(p.len(), 3);
        assert_eq!(p.degree_bound(), 3);
    }

    #[test]
    fn test_no_trim() {
        let mut p =
            Polynomial::<GL4>::with_coefficients(vec![gl4(0), gl4(0), gl4(12), gl4(34), gl4(56)]);
        p = p.trim();
        assert_eq!(p.len(), 5);
        assert_eq!(p.degree_bound(), 5);
    }

    #[test]
    fn test_trim_all_zero() {
        let mut p = Polynomial::<GL4>::with_coefficients(vec![gl4(0), gl4(0), gl4(0)]);
        p = p.trim();
        assert_eq!(p.len(), p.degree_bound());
        assert_eq!(p, Polynomial::default());
    }

    #[test]
    fn test_pad_extends() {
        let mut p = Polynomial::<GL4>::with_coefficients(vec![gl4(12), gl4(34)]);
        p = p.pad(5);
        assert_eq!(p.len(), 5);
        assert_eq!(p.take(), vec![gl4(12), gl4(34), gl4(0), gl4(0), gl4(0)]);
    }

    #[test]
    fn test_pad_exact() {
        let mut p = Polynomial::<GL4>::with_coefficients(vec![gl4(12), gl4(34), gl4(56)]);
        p = p.pad(3);
        assert_eq!(p.len(), 3);
        assert_eq!(p.take(), vec![gl4(12), gl4(34), gl4(56)]);
    }

    #[test]
    fn test_pad_no_shrink() {
        let mut p = Polynomial::<GL4>::with_coefficients(vec![gl4(12), gl4(34), gl4(56), gl4(78)]);
        p = p.pad(2);
        assert_eq!(p.len(), 4);
        assert_eq!(p.take(), vec![gl4(12), gl4(34), gl4(56), gl4(78)]);
    }

    #[test]
    fn test_pad_empty() {
        let mut p = Polynomial::<GL4>::default();
        p = p.pad(3);
        assert_eq!(p.len(), 3);
        assert_eq!(p.take(), vec![gl4(0), gl4(0), gl4(0)]);
    }

    #[test]
    fn test_pad_zero_bound() {
        let mut p = Polynomial::<GL4>::with_coefficients(vec![gl4(12), gl4(34)]);
        p = p.pad(0);
        assert_eq!(p.len(), 2);
        assert_eq!(p.take(), vec![gl4(12), gl4(34)]);
    }

    #[test]
    fn test_pad_preserves_evaluation() {
        let mut p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let before = p.evaluate(gl4(7));
        p = p.pad(6);
        assert_eq!(p.evaluate(gl4(7)), before);
    }

    #[test]
    fn test_no_roots() {
        let p = from_roots(&[]);
        assert_eq!(p.len(), 1);
        assert_eq!(p.degree_bound(), 1);
        assert_ne!(p.evaluate(gl4(12)), gl4(0));
        assert_ne!(p.evaluate(gl4(34)), gl4(0));
        assert_ne!(p.evaluate(gl4(56)), gl4(0));
        assert_ne!(p.evaluate(gl4(78)), gl4(0));
        assert_ne!(p.evaluate(gl4(90)), gl4(0));
        assert_ne!(p.evaluate(gl4(13)), gl4(0));
        assert_ne!(p.evaluate(gl4(57)), gl4(0));
        assert_ne!(p.evaluate(gl4(92)), gl4(0));
        assert_ne!(p.evaluate(gl4(46)), gl4(0));
        assert_ne!(p.evaluate(gl4(80)), gl4(0));
    }

    #[test]
    fn test_one_root() {
        let p = from_roots(&[gl4(12)]);
        assert_eq!(p.len(), 2);
        assert_eq!(p.degree_bound(), 2);
        assert_eq!(p.evaluate(gl4(12)), gl4(0));
        assert_ne!(p.evaluate(gl4(34)), gl4(0));
        assert_ne!(p.evaluate(gl4(56)), gl4(0));
        assert_ne!(p.evaluate(gl4(78)), gl4(0));
        assert_ne!(p.evaluate(gl4(90)), gl4(0));
        assert_ne!(p.evaluate(gl4(13)), gl4(0));
        assert_ne!(p.evaluate(gl4(57)), gl4(0));
        assert_ne!(p.evaluate(gl4(92)), gl4(0));
        assert_ne!(p.evaluate(gl4(46)), gl4(0));
        assert_ne!(p.evaluate(gl4(80)), gl4(0));
        let (q, v) = p.horner(gl4(12));
        assert_eq!(q.len(), 1);
        assert_eq!(q.degree_bound(), 1);
        assert_eq!(v, gl4(0));
        let (q, v) = p.horner(gl4(34));
        assert_eq!(q.len(), 1);
        assert_eq!(q.degree_bound(), 1);
        assert_ne!(v, gl4(0));
    }

    #[test]
    fn test_three_roots() {
        let p = from_roots(&[gl4(12), gl4(34), gl4(56)]);
        assert_eq!(p.len(), 4);
        assert_eq!(p.degree_bound(), 4);
        assert_eq!(p.evaluate(gl4(12)), gl4(0));
        assert_eq!(p.evaluate(gl4(34)), gl4(0));
        assert_eq!(p.evaluate(gl4(56)), gl4(0));
        assert_ne!(p.evaluate(gl4(78)), gl4(0));
        assert_ne!(p.evaluate(gl4(90)), gl4(0));
        assert_ne!(p.evaluate(gl4(13)), gl4(0));
        assert_ne!(p.evaluate(gl4(57)), gl4(0));
        assert_ne!(p.evaluate(gl4(92)), gl4(0));
        assert_ne!(p.evaluate(gl4(46)), gl4(0));
        assert_ne!(p.evaluate(gl4(80)), gl4(0));
        let (q, v) = p.horner(gl4(12));
        assert_eq!(q.len(), 3);
        assert_eq!(q.degree_bound(), 3);
        assert_eq!(v, gl4(0));
        let (q, v) = q.horner(gl4(34));
        assert_eq!(q.len(), 2);
        assert_eq!(q.degree_bound(), 2);
        assert_eq!(v, gl4(0));
        let (q, v) = q.horner(gl4(56));
        assert_eq!(q.len(), 1);
        assert_eq!(q.degree_bound(), 1);
        assert_eq!(v, gl4(0));
        let (q, v) = p.horner(gl4(78));
        assert_eq!(q.len(), 3);
        assert_eq!(q.degree_bound(), 3);
        assert_ne!(v, gl4(0));
        let (q, v) = p.horner(gl4(90));
        assert_eq!(q.len(), 3);
        assert_eq!(q.degree_bound(), 3);
        assert_ne!(v, gl4(0));
    }

    #[test]
    fn test_three_roots_reverse_order() {
        let p = from_roots(&[gl4(56), gl4(34), gl4(12)]);
        assert_eq!(p.len(), 4);
        assert_eq!(p.degree_bound(), 4);
        assert_eq!(p.evaluate(gl4(12)), gl4(0));
        assert_eq!(p.evaluate(gl4(34)), gl4(0));
        assert_eq!(p.evaluate(gl4(56)), gl4(0));
        assert_ne!(p.evaluate(gl4(78)), gl4(0));
        assert_ne!(p.evaluate(gl4(90)), gl4(0));
        assert_ne!(p.evaluate(gl4(13)), gl4(0));
        assert_ne!(p.evaluate(gl4(57)), gl4(0));
        assert_ne!(p.evaluate(gl4(92)), gl4(0));
        assert_ne!(p.evaluate(gl4(46)), gl4(0));
        assert_ne!(p.evaluate(gl4(80)), gl4(0));
        let (q, v) = p.horner(gl4(12));
        assert_eq!(q.len(), 3);
        assert_eq!(q.degree_bound(), 3);
        assert_eq!(v, gl4(0));
        let (q, v) = q.horner(gl4(34));
        assert_eq!(q.len(), 2);
        assert_eq!(q.degree_bound(), 2);
        assert_eq!(v, gl4(0));
        let (q, v) = q.horner(gl4(56));
        assert_eq!(q.len(), 1);
        assert_eq!(q.degree_bound(), 1);
        assert_eq!(v, gl4(0));
        let (q, v) = p.horner(gl4(78));
        assert_eq!(q.len(), 3);
        assert_eq!(q.degree_bound(), 3);
        assert_ne!(v, gl4(0));
        let (q, v) = p.horner(gl4(90));
        assert_eq!(q.len(), 3);
        assert_eq!(q.degree_bound(), 3);
        assert_ne!(v, gl4(0));
    }

    #[test]
    fn test_seven_roots() {
        let p = from_roots(&[
            gl4(12),
            gl4(34),
            gl4(56),
            gl4(78),
            gl4(90),
            gl4(13),
            gl4(57),
        ]);
        assert_eq!(p.len(), 8);
        assert_eq!(p.degree_bound(), 8);
        assert_eq!(p.evaluate(gl4(12)), gl4(0));
        assert_eq!(p.evaluate(gl4(34)), gl4(0));
        assert_eq!(p.evaluate(gl4(56)), gl4(0));
        assert_eq!(p.evaluate(gl4(78)), gl4(0));
        assert_eq!(p.evaluate(gl4(90)), gl4(0));
        assert_eq!(p.evaluate(gl4(13)), gl4(0));
        assert_eq!(p.evaluate(gl4(57)), gl4(0));
        assert_ne!(p.evaluate(gl4(92)), gl4(0));
        assert_ne!(p.evaluate(gl4(46)), gl4(0));
        assert_ne!(p.evaluate(gl4(80)), gl4(0));
    }

    #[test]
    fn test_seven_roots_reverse_order() {
        let p = from_roots(&[
            gl4(57),
            gl4(13),
            gl4(90),
            gl4(78),
            gl4(56),
            gl4(34),
            gl4(12),
        ]);
        assert_eq!(p.len(), 8);
        assert_eq!(p.degree_bound(), 8);
        assert_eq!(p.evaluate(gl4(12)), gl4(0));
        assert_eq!(p.evaluate(gl4(34)), gl4(0));
        assert_eq!(p.evaluate(gl4(56)), gl4(0));
        assert_eq!(p.evaluate(gl4(78)), gl4(0));
        assert_eq!(p.evaluate(gl4(90)), gl4(0));
        assert_eq!(p.evaluate(gl4(13)), gl4(0));
        assert_eq!(p.evaluate(gl4(57)), gl4(0));
        assert_ne!(p.evaluate(gl4(92)), gl4(0));
        assert_ne!(p.evaluate(gl4(46)), gl4(0));
        assert_ne!(p.evaluate(gl4(80)), gl4(0));
    }

    #[test]
    fn test_duplicate_roots() {
        assert!(
            Polynomial::<GL4>::from_roots(
                &[
                    gl4(12),
                    gl4(34),
                    gl4(56),
                    gl4(12),
                    gl4(90),
                    gl4(12),
                    gl4(57),
                ],
                GL4::random_default()
            )
            .is_err()
        );
    }

    #[test]
    fn test_interpolate_zero_points() {
        let p = Polynomial::<GL4>::interpolate(&[]).unwrap();
        assert_eq!(p, Polynomial::default());
    }

    #[test]
    fn test_interpolate_one_point1() {
        let p = Polynomial::<GL4>::interpolate(&[(gl4(12), gl4(34))]).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.degree_bound(), 1);
        assert_eq!(p.evaluate(gl4(12)), gl4(34));
    }

    #[test]
    fn test_interpolate_one_point2() {
        let p = Polynomial::<GL4>::interpolate(&[(gl4(34), gl4(56))]).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.degree_bound(), 1);
        assert_eq!(p.evaluate(gl4(34)), gl4(56));
    }

    #[test]
    fn test_interpolate_two_points1() {
        let p = Polynomial::<GL4>::interpolate(&[(gl4(12), gl4(34)), (gl4(56), gl4(78))]).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p.degree_bound(), 2);
        assert_eq!(p.evaluate(gl4(12)), gl4(34));
        assert_eq!(p.evaluate(gl4(56)), gl4(78));
    }

    #[test]
    fn test_interpolate_two_points2() {
        let p = Polynomial::<GL4>::interpolate(&[(gl4(34), gl4(12)), (gl4(78), gl4(56))]).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p.degree_bound(), 2);
        assert_eq!(p.evaluate(gl4(34)), gl4(12));
        assert_eq!(p.evaluate(gl4(78)), gl4(56));
    }

    #[test]
    fn test_interpolate_three_points1() {
        let p = Polynomial::<GL4>::interpolate(&[
            (gl4(12), gl4(34)),
            (gl4(56), gl4(78)),
            (gl4(90), gl4(12)),
        ])
        .unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p.degree_bound(), 3);
        assert_eq!(p.evaluate(gl4(12)), gl4(34));
        assert_eq!(p.evaluate(gl4(56)), gl4(78));
        assert_eq!(p.evaluate(gl4(90)), gl4(12));
    }

    #[test]
    fn test_interpolate_three_points2() {
        let p = Polynomial::<GL4>::interpolate(&[
            (gl4(34), gl4(12)),
            (gl4(78), gl4(56)),
            (gl4(12), gl4(90)),
        ])
        .unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p.degree_bound(), 3);
        assert_eq!(p.evaluate(gl4(34)), gl4(12));
        assert_eq!(p.evaluate(gl4(78)), gl4(56));
        assert_eq!(p.evaluate(gl4(12)), gl4(90));
    }

    #[test]
    fn test_duplicate_coordinates() {
        assert!(
            Polynomial::<GL4>::interpolate(&[
                (gl4(12), gl4(34)),
                (gl4(56), gl4(78)),
                (gl4(12), gl4(90)),
            ])
            .is_err()
        );
    }

    #[test]
    fn test_encode2_one_value_1() {
        let p1 = Polynomial::<GL4>::encode2(vec![gl4(42)]);
        let p2 = Polynomial::<GL4>::encode2(vec![gl4(42)]);
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 1);
        assert_eq!(p1.degree_bound(), 1);
        assert_eq!(p2.len(), 1);
        assert_eq!(p2.degree_bound(), 1);
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(0, 1).into()),
            gl4(42)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(0, 1), gl4(42));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(0, 1).into()),
            gl4(42)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(0, 1), gl4(42));
    }

    #[test]
    fn test_encode2_one_value_2() {
        let p1 = Polynomial::<GL4>::encode2(vec![gl4(42)]);
        let p2 = Polynomial::<GL4>::encode2(vec![gl4(123)]);
        assert_eq!(p2.len(), 1);
        assert_eq!(p2.degree_bound(), 1);
        assert_ne!(p1, p2);
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(0, 1).into()),
            gl4(123)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(0, 1), gl4(123));
    }

    #[test]
    fn test_encode2_two_values_1() {
        let p1 = Polynomial::<GL4>::encode2(vec![gl4(12), gl4(34)]);
        let p2 = Polynomial::<GL4>::encode2(vec![gl4(12), gl4(34)]);
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 2);
        assert_eq!(p1.degree_bound(), 2);
        assert_eq!(p2.len(), 2);
        assert_eq!(p2.degree_bound(), 2);
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(0, 2).into()),
            gl4(12)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(0, 2), gl4(12));
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(1, 2).into()),
            gl4(34)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(1, 2), gl4(34));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(0, 2).into()),
            gl4(12)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(0, 2), gl4(12));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(1, 2).into()),
            gl4(34)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(1, 2), gl4(34));
    }

    #[test]
    fn test_encode2_two_values_2() {
        let p1 = Polynomial::<GL4>::encode2(vec![gl4(12), gl4(34)]);
        let p2 = Polynomial::<GL4>::encode2(vec![gl4(78), gl4(56)]);
        assert_eq!(p1.len(), 2);
        assert_eq!(p1.degree_bound(), 2);
        assert_eq!(p2.len(), 2);
        assert_eq!(p2.degree_bound(), 2);
        assert_ne!(p1, p2);
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(0, 2).into()),
            gl4(78)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(0, 2), gl4(78));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(1, 2).into()),
            gl4(56)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(1, 2), gl4(56));
    }

    #[test]
    fn test_encode2_three_values_1() {
        let p1 = Polynomial::<GL4>::encode2(vec![gl4(12), gl4(34), gl4(56)]);
        let p2 = Polynomial::<GL4>::encode2(vec![gl4(12), gl4(34), gl4(56)]);
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 4);
        assert_eq!(p1.degree_bound(), 4);
        assert_eq!(p2.len(), 4);
        assert_eq!(p2.degree_bound(), 4);
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(0, 3).into()),
            gl4(12)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(0, 3), gl4(12));
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(0, 4).into()),
            gl4(12)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(0, 4), gl4(12));
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(1, 3).into()),
            gl4(34)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(1, 3), gl4(34));
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(1, 4).into()),
            gl4(34)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(1, 4), gl4(34));
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(2, 3).into()),
            gl4(56)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(2, 3), gl4(56));
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(2, 4).into()),
            gl4(56)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(2, 4), gl4(56));
        assert_eq!(
            p1.evaluate(Polynomial::<GL4>::domain_element2(3, 4).into()),
            gl4(0)
        );
        assert_eq!(p1.evaluate_on_two_adic_domain(3, 4), gl4(0));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(0, 3).into()),
            gl4(12)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(0, 3), gl4(12));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(0, 4).into()),
            gl4(12)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(0, 4), gl4(12));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(1, 3).into()),
            gl4(34)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(1, 3), gl4(34));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(1, 4).into()),
            gl4(34)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(1, 4), gl4(34));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(2, 3).into()),
            gl4(56)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(2, 3), gl4(56));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(2, 4).into()),
            gl4(56)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(2, 4), gl4(56));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(3, 4).into()),
            gl4(0)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(3, 4), gl4(0));
    }

    #[test]
    fn test_encode2_three_values_2() {
        let p1 = Polynomial::<GL4>::encode2(vec![gl4(12), gl4(34), gl4(56)]);
        let p2 = Polynomial::<GL4>::encode2(vec![gl4(90), gl4(78), gl4(34)]);
        assert_eq!(p1.len(), 4);
        assert_eq!(p1.degree_bound(), 4);
        assert_eq!(p2.len(), 4);
        assert_eq!(p2.degree_bound(), 4);
        assert_ne!(p1, p2);
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(0, 3).into()),
            gl4(90)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(0, 3), gl4(90));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(0, 4).into()),
            gl4(90)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(0, 4), gl4(90));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(1, 3).into()),
            gl4(78)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(1, 3), gl4(78));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(1, 4).into()),
            gl4(78)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(1, 4), gl4(78));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(2, 3).into()),
            gl4(34)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(2, 3), gl4(34));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(2, 4).into()),
            gl4(34)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(2, 4), gl4(34));
        assert_eq!(
            p2.evaluate(Polynomial::<GL4>::domain_element2(3, 4).into()),
            gl4(0)
        );
        assert_eq!(p2.evaluate_on_two_adic_domain(3, 4), gl4(0));
    }

    #[test]
    fn test_encode2_four_values() {
        let p = Polynomial::<GL4>::encode2(vec![gl4(12), gl4(34), gl4(56), gl4(78)]);
        assert_eq!(p.len(), 4);
        assert_eq!(p.degree_bound(), 4);
        assert_eq!(
            p.evaluate(Polynomial::<GL4>::domain_element2(0, 4).into()),
            gl4(12)
        );
        assert_eq!(p.evaluate_on_two_adic_domain(0, 4), gl4(12));
        assert_eq!(
            p.evaluate(Polynomial::<GL4>::domain_element2(1, 4).into()),
            gl4(34)
        );
        assert_eq!(p.evaluate_on_two_adic_domain(1, 4), gl4(34));
        assert_eq!(
            p.evaluate(Polynomial::<GL4>::domain_element2(2, 4).into()),
            gl4(56)
        );
        assert_eq!(p.evaluate_on_two_adic_domain(2, 4), gl4(56));
        assert_eq!(
            p.evaluate(Polynomial::<GL4>::domain_element2(3, 4).into()),
            gl4(78)
        );
        assert_eq!(p.evaluate_on_two_adic_domain(3, 4), gl4(78));
    }

    #[test]
    fn test_decode2_one_value() {
        let values = vec![gl4(42)];
        let polynomial = Polynomial::<GL4>::encode2(values.clone());
        assert_eq!(polynomial.decode2(), values);
    }

    #[test]
    fn test_decode2_two_values() {
        let values = vec![gl4(12), gl4(34)];
        let polynomial = Polynomial::<GL4>::encode2(values.clone());
        assert_eq!(polynomial.decode2(), values);
    }

    #[test]
    fn test_decode2_three_values() {
        let polynomial = Polynomial::<GL4>::encode2(vec![gl4(12), gl4(34), gl4(56)]);
        assert_eq!(
            polynomial.decode2(),
            vec![gl4(12), gl4(34), gl4(56), gl4(0)]
        );
    }

    #[test]
    fn test_decode2_four_values() {
        let values = vec![gl4(12), gl4(34), gl4(56), gl4(78)];
        let polynomial = Polynomial::<GL4>::encode2(values.clone());
        assert_eq!(polynomial.decode2(), values);
    }

    #[test]
    fn test_encode3_one_value_1() {
        let p1 = Polynomial::<BS>::encode3(vec![bs(42)]);
        let p2 = Polynomial::<BS>::encode3(vec![bs(42)]);
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 1);
        assert_eq!(p1.degree_bound(), 1);
        assert_eq!(p2.len(), 1);
        assert_eq!(p2.degree_bound(), 1);
        assert_eq!(p1.evaluate(Polynomial::domain_element3(0, 1)), bs(42));
        assert_eq!(p1.evaluate_on_three_adic_domain(0, 1), bs(42));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(0, 1)), bs(42));
        assert_eq!(p2.evaluate_on_three_adic_domain(0, 1), bs(42));
    }

    #[test]
    fn test_encode3_one_value_2() {
        let p1 = Polynomial::<BS>::encode3(vec![bs(42)]);
        let p2 = Polynomial::<BS>::encode3(vec![bs(123)]);
        assert_eq!(p2.len(), 1);
        assert_eq!(p2.degree_bound(), 1);
        assert_ne!(p1, p2);
        assert_eq!(p2.evaluate(Polynomial::domain_element3(0, 1)), bs(123));
        assert_eq!(p2.evaluate_on_three_adic_domain(0, 1), bs(123));
    }

    #[test]
    fn test_encode3_two_values_1() {
        let p1 = Polynomial::<BS>::encode3(vec![bs(12), bs(34)]);
        let p2 = Polynomial::<BS>::encode3(vec![bs(12), bs(34)]);
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 3);
        assert_eq!(p1.degree_bound(), 3);
        assert_eq!(p2.len(), 3);
        assert_eq!(p2.degree_bound(), 3);
        assert_eq!(p1.evaluate(Polynomial::domain_element3(0, 2)), bs(12));
        assert_eq!(p1.evaluate_on_three_adic_domain(0, 2), bs(12));
        assert_eq!(p1.evaluate(Polynomial::domain_element3(0, 3)), bs(12));
        assert_eq!(p1.evaluate_on_three_adic_domain(0, 3), bs(12));
        assert_eq!(p1.evaluate(Polynomial::domain_element3(1, 2)), bs(34));
        assert_eq!(p1.evaluate_on_three_adic_domain(1, 2), bs(34));
        assert_eq!(p1.evaluate(Polynomial::domain_element3(1, 3)), bs(34));
        assert_eq!(p1.evaluate_on_three_adic_domain(1, 3), bs(34));
        assert_eq!(p1.evaluate(Polynomial::domain_element3(2, 3)), bs(0));
        assert_eq!(p1.evaluate_on_three_adic_domain(2, 3), bs(0));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(0, 2)), bs(12));
        assert_eq!(p2.evaluate_on_three_adic_domain(0, 2), bs(12));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(0, 3)), bs(12));
        assert_eq!(p2.evaluate_on_three_adic_domain(0, 3), bs(12));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(1, 2)), bs(34));
        assert_eq!(p2.evaluate_on_three_adic_domain(1, 2), bs(34));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(1, 3)), bs(34));
        assert_eq!(p2.evaluate_on_three_adic_domain(1, 3), bs(34));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(2, 3)), bs(0));
        assert_eq!(p2.evaluate_on_three_adic_domain(2, 3), bs(0));
    }

    #[test]
    fn test_encode3_two_values_2() {
        let p1 = Polynomial::<BS>::encode3(vec![bs(12), bs(34)]);
        let p2 = Polynomial::<BS>::encode3(vec![bs(78), bs(56)]);
        assert_eq!(p1.len(), 3);
        assert_eq!(p1.degree_bound(), 3);
        assert_eq!(p2.len(), 3);
        assert_eq!(p2.degree_bound(), 3);
        assert_ne!(p1, p2);
        assert_eq!(p2.evaluate(Polynomial::domain_element3(0, 2)), bs(78));
        assert_eq!(p2.evaluate_on_three_adic_domain(0, 2), bs(78));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(1, 2)), bs(56));
        assert_eq!(p2.evaluate_on_three_adic_domain(1, 2), bs(56));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(2, 3)), bs(0));
        assert_eq!(p2.evaluate_on_three_adic_domain(2, 3), bs(0));
    }

    #[test]
    fn test_encode3_three_values_1() {
        let p1 = Polynomial::<BS>::encode3(vec![bs(12), bs(34), bs(56)]);
        let p2 = Polynomial::<BS>::encode3(vec![bs(12), bs(34), bs(56)]);
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 3);
        assert_eq!(p1.degree_bound(), 3);
        assert_eq!(p2.len(), 3);
        assert_eq!(p2.degree_bound(), 3);
        assert_eq!(p1.evaluate(Polynomial::domain_element3(0, 3)), bs(12));
        assert_eq!(p1.evaluate_on_three_adic_domain(0, 3), bs(12));
        assert_eq!(p1.evaluate(Polynomial::domain_element3(1, 3)), bs(34));
        assert_eq!(p1.evaluate_on_three_adic_domain(1, 3), bs(34));
        assert_eq!(p1.evaluate(Polynomial::domain_element3(2, 3)), bs(56));
        assert_eq!(p1.evaluate_on_three_adic_domain(2, 3), bs(56));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(0, 3)), bs(12));
        assert_eq!(p2.evaluate_on_three_adic_domain(0, 3), bs(12));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(1, 3)), bs(34));
        assert_eq!(p2.evaluate_on_three_adic_domain(1, 3), bs(34));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(2, 3)), bs(56));
        assert_eq!(p2.evaluate_on_three_adic_domain(2, 3), bs(56));
    }

    #[test]
    fn test_encode3_three_values_2() {
        let p1 = Polynomial::<BS>::encode3(vec![bs(12), bs(34), bs(56)]);
        let p2 = Polynomial::<BS>::encode3(vec![bs(90), bs(78), bs(34)]);
        assert_eq!(p1.len(), 3);
        assert_eq!(p1.degree_bound(), 3);
        assert_eq!(p2.len(), 3);
        assert_eq!(p2.degree_bound(), 3);
        assert_ne!(p1, p2);
        assert_eq!(p2.evaluate(Polynomial::domain_element3(0, 3)), bs(90));
        assert_eq!(p2.evaluate_on_three_adic_domain(0, 3), bs(90));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(1, 3)), bs(78));
        assert_eq!(p2.evaluate_on_three_adic_domain(1, 3), bs(78));
        assert_eq!(p2.evaluate(Polynomial::domain_element3(2, 3)), bs(34));
        assert_eq!(p2.evaluate_on_three_adic_domain(2, 3), bs(34));
    }

    #[test]
    fn test_encode3_nine_values3() {
        let p = Polynomial::<BS>::encode3(vec![
            bs(12),
            bs(34),
            bs(56),
            bs(78),
            bs(90),
            bs(11),
            bs(22),
            bs(33),
            bs(44),
        ]);
        assert_eq!(p.len(), 9);
        assert_eq!(p.degree_bound(), 9);
        assert_eq!(p.evaluate(Polynomial::domain_element3(0, 9)), bs(12));
        assert_eq!(p.evaluate_on_three_adic_domain(0, 9), bs(12));
        assert_eq!(p.evaluate(Polynomial::domain_element3(1, 9)), bs(34));
        assert_eq!(p.evaluate_on_three_adic_domain(1, 9), bs(34));
        assert_eq!(p.evaluate(Polynomial::domain_element3(2, 9)), bs(56));
        assert_eq!(p.evaluate_on_three_adic_domain(2, 9), bs(56));
        assert_eq!(p.evaluate(Polynomial::domain_element3(3, 9)), bs(78));
        assert_eq!(p.evaluate_on_three_adic_domain(3, 9), bs(78));
        assert_eq!(p.evaluate(Polynomial::domain_element3(4, 9)), bs(90));
        assert_eq!(p.evaluate_on_three_adic_domain(4, 9), bs(90));
        assert_eq!(p.evaluate(Polynomial::domain_element3(5, 9)), bs(11));
        assert_eq!(p.evaluate_on_three_adic_domain(5, 9), bs(11));
        assert_eq!(p.evaluate(Polynomial::domain_element3(6, 9)), bs(22));
        assert_eq!(p.evaluate_on_three_adic_domain(6, 9), bs(22));
        assert_eq!(p.evaluate(Polynomial::domain_element3(7, 9)), bs(33));
        assert_eq!(p.evaluate_on_three_adic_domain(7, 9), bs(33));
        assert_eq!(p.evaluate(Polynomial::domain_element3(8, 9)), bs(44));
        assert_eq!(p.evaluate_on_three_adic_domain(8, 9), bs(44));
    }

    #[test]
    fn test_decode3_one_value() {
        let values = vec![bs(42)];
        let polynomial = Polynomial::<BS>::encode3(values.clone());
        assert_eq!(polynomial.decode3(), values);
    }

    #[test]
    fn test_decode3_two_values() {
        let values = vec![bs(12), bs(34)];
        let polynomial = Polynomial::<BS>::encode3(values.clone());
        assert_eq!(polynomial.decode3(), vec![bs(12), bs(34), bs(0)]);
    }

    #[test]
    fn test_decode3_three_values() {
        let values = vec![bs(12), bs(34), bs(56)];
        let polynomial = Polynomial::<BS>::encode3(values.clone());
        assert_eq!(polynomial.decode3(), values);
    }

    #[test]
    fn test_decode3_nine_values() {
        let values = vec![
            bs(12),
            bs(34),
            bs(56),
            bs(78),
            bs(90),
            bs(11),
            bs(22),
            bs(33),
            bs(44),
        ];
        let polynomial = Polynomial::<BS>::encode3(values.clone());
        assert_eq!(polynomial.decode3(), values);
    }

    #[test]
    fn test_add_same_length() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        assert_eq!(
            p1 + p2,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(33)])
        );
    }

    #[test]
    fn test_add_lhs_longer() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        assert_eq!(
            p1 + p2,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(3)])
        );
    }

    #[test]
    fn test_add_rhs_longer() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        assert_eq!(
            p1 + p2,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(30)])
        );
    }

    #[test]
    fn test_add_commutative() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        assert_eq!(p1.clone() + p2.clone(), p2 + p1);
    }

    #[test]
    fn test_add_ref_same_length() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        assert_eq!(
            p1 + &p2,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(33)])
        );
    }

    #[test]
    fn test_add_ref_lhs_longer() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        assert_eq!(
            p1 + &p2,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(3)])
        );
    }

    #[test]
    fn test_add_ref_rhs_longer() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        assert_eq!(
            p1 + &p2,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(30)])
        );
    }

    #[test]
    fn test_add_ref_consistent_with_add() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        assert_eq!(p1.clone() + &p2, p1 + p2);
    }

    #[test]
    fn test_add_assign_same_length() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        p1 += p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(33)])
        );
    }

    #[test]
    fn test_add_assign_lhs_longer() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        p1 += p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(3)])
        );
    }

    #[test]
    fn test_add_assign_rhs_longer() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        p1 += p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(30)])
        );
    }

    #[test]
    fn test_add_assign_consistent_with_add() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let mut p1_assign = p1.clone();
        p1_assign += p2.clone();
        assert_eq!(p1_assign, p1 + p2);
    }

    #[test]
    fn test_add_assign_ref_same_length() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        p1 += &p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(33)])
        );
    }

    #[test]
    fn test_add_assign_ref_lhs_longer() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        p1 += &p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(3)])
        );
    }

    #[test]
    fn test_add_assign_ref_rhs_longer() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        p1 += &p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(11), gl4(22), gl4(30)])
        );
    }

    #[test]
    fn test_add_assign_ref_consistent_with_add_assign() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let mut p1_assign_ref = p1.clone();
        p1_assign_ref += &p2;
        let mut p1_assign = p1;
        p1_assign += p2;
        assert_eq!(p1_assign_ref, p1_assign);
    }

    #[test]
    fn test_sum_empty() {
        let polynomials: Vec<Polynomial<GL4>> = vec![];
        assert_eq!(
            polynomials.into_iter().sum::<Polynomial<GL4>>(),
            Polynomial::default()
        );
    }

    #[test]
    fn test_sum_one_polynomial() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!(vec![p.clone()].into_iter().sum::<Polynomial<GL4>>(), p);
    }

    #[test]
    fn test_sum_several_polynomials() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p3 = Polynomial::<GL4>::with_coefficients(vec![gl4(100)]);
        assert_eq!(
            vec![p1.clone(), p2.clone(), p3.clone()]
                .into_iter()
                .sum::<Polynomial<GL4>>(),
            p1 + p2 + p3
        );
    }

    #[test]
    fn test_sum_ref_empty() {
        let polynomials: Vec<Polynomial<GL4>> = vec![];
        assert_eq!(
            polynomials.iter().sum::<Polynomial<GL4>>(),
            Polynomial::default()
        );
    }

    #[test]
    fn test_sum_ref_one_polynomial() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!([p.clone()].iter().sum::<Polynomial<GL4>>(), p);
    }

    #[test]
    fn test_sum_ref_several_polynomials() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p3 = Polynomial::<GL4>::with_coefficients(vec![gl4(100)]);
        let polynomials = [p1.clone(), p2.clone(), p3.clone()];
        assert_eq!(polynomials.iter().sum::<Polynomial<GL4>>(), p1 + p2 + p3);
    }

    #[test]
    fn test_sum_ref_consistent_with_sum() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let polynomials = vec![p1, p2];
        assert_eq!(
            polynomials.iter().sum::<Polynomial<GL4>>(),
            polynomials.into_iter().sum::<Polynomial<GL4>>()
        );
    }

    #[test]
    fn test_sub_same_length() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!(
            p1 - p2,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), gl4(27)])
        );
    }

    #[test]
    fn test_sub_lhs_longer() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        assert_eq!(
            p1 - p2,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), gl4(30)])
        );
    }

    #[test]
    fn test_sub_rhs_longer() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!(
            p1 - p2,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), -gl4(3)])
        );
    }

    #[test]
    fn test_sub_anticommutative() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!(p1.clone() - p2.clone(), -(p2 - p1));
    }

    #[test]
    fn test_sub_ref_same_length() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!(
            p1 - &p2,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), gl4(27)])
        );
    }

    #[test]
    fn test_sub_ref_lhs_longer() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        assert_eq!(
            p1 - &p2,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), gl4(30)])
        );
    }

    #[test]
    fn test_sub_ref_rhs_longer() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!(
            p1 - &p2,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), -gl4(3)])
        );
    }

    #[test]
    fn test_sub_ref_consistent_with_sub() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!(p1.clone() - &p2, p1 - p2);
    }

    #[test]
    fn test_sub_assign_same_length() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        p1 -= p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), gl4(27)])
        );
    }

    #[test]
    fn test_sub_assign_lhs_longer() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        p1 -= p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), gl4(30)])
        );
    }

    #[test]
    fn test_sub_assign_rhs_longer() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        p1 -= p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), -gl4(3)])
        );
    }

    #[test]
    fn test_sub_assign_consistent_with_sub() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let mut p1_assign = p1.clone();
        p1_assign -= p2.clone();
        assert_eq!(p1_assign, p1 - p2);
    }

    #[test]
    fn test_sub_assign_ref_same_length() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        p1 -= &p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), gl4(27)])
        );
    }

    #[test]
    fn test_sub_assign_ref_lhs_longer() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20), gl4(30)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        p1 -= &p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), gl4(30)])
        );
    }

    #[test]
    fn test_sub_assign_ref_rhs_longer() {
        let mut p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        p1 -= &p2;
        assert_eq!(
            p1,
            Polynomial::with_coefficients(vec![gl4(9), gl4(18), -gl4(3)])
        );
    }

    #[test]
    fn test_sub_assign_ref_consistent_with_sub_assign() {
        let p1 = Polynomial::<GL4>::with_coefficients(vec![gl4(10), gl4(20)]);
        let p2 = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        let mut p1_assign_ref = p1.clone();
        p1_assign_ref -= &p2;
        let mut p1_assign = p1;
        p1_assign -= p2;
        assert_eq!(p1_assign_ref, p1_assign);
    }

    #[test]
    fn test_multiply_empty() {
        let p1 = Polynomial::<GL4>::default();
        let p2 = Polynomial::<GL4>::default();
        assert_eq!(p1.multiply(p2), Polynomial::default());
    }

    #[test]
    fn test_multiply_empty_by_non_empty() {
        let p1 = Polynomial::<GL4>::default();
        let p2 = Polynomial {
            coefficients: vec![gl4(12), gl4(34)],
        };
        assert_eq!(p1.multiply(p2), Polynomial::default());
    }

    #[test]
    fn test_multiply_non_empty_by_empty() {
        let p1 = Polynomial {
            coefficients: vec![gl4(56), gl4(78)],
        };
        let p2 = Polynomial::<GL4>::default();
        assert_eq!(p1.multiply(p2), Polynomial::default());
    }

    #[test]
    fn test_multiply_constant() {
        let p1 = Polynomial {
            coefficients: vec![gl4(3)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(12), gl4(34), gl4(56)],
        };
        assert_eq!(
            p1.multiply(p2),
            Polynomial {
                coefficients: vec![gl4(36), gl4(102), gl4(168)]
            }
        );
    }

    #[test]
    fn test_multiply_by_constant() {
        let p1 = Polynomial {
            coefficients: vec![gl4(12), gl4(34), gl4(56)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3)],
        };
        assert_eq!(
            p1.multiply(p2),
            Polynomial {
                coefficients: vec![gl4(36), gl4(102), gl4(168)]
            }
        );
    }

    #[test]
    fn test_multiply_constant_by_constant() {
        let p1 = Polynomial {
            coefficients: vec![gl4(12)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(34)],
        };
        assert_eq!(
            p1.multiply(p2),
            Polynomial {
                coefficients: vec![gl4(408)]
            }
        );
    }

    #[test]
    fn test_multiply_polynomials1() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4)],
        };
        let result = Polynomial {
            coefficients: vec![gl4(3), gl4(10), gl4(8)],
        };
        assert_eq!(p1.clone().multiply(p2.clone()), result);
        assert_eq!(p2.multiply(p1), result);
    }

    #[test]
    fn test_multiply_polynomials2() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        let result = Polynomial {
            coefficients: vec![gl4(3), gl4(10), gl4(13), gl4(10)],
        };
        assert_eq!(p1.clone().multiply(p2.clone()), result);
        assert_eq!(p2.multiply(p1), result);
    }

    #[test]
    fn test_polynomial_mul_op() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        let result = Polynomial {
            coefficients: vec![gl4(3), gl4(10), gl4(13), gl4(10)],
        };
        assert_eq!(p1.clone() * p2.clone(), result);
        assert_eq!(p2 * p1, result);
    }

    #[test]
    fn test_polynomial_mul_ref_op() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        let result = Polynomial {
            coefficients: vec![gl4(3), gl4(10), gl4(13), gl4(10)],
        };
        assert_eq!(p1.clone() * &p2, result);
        assert_eq!(p2 * &p1, result);
    }

    #[test]
    fn test_polynomial_mul_assign() {
        let mut p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        p1 *= p2;
        assert_eq!(
            p1,
            Polynomial {
                coefficients: vec![gl4(3), gl4(10), gl4(13), gl4(10)],
            }
        );
    }

    #[test]
    fn test_polynomial_mul_assign_ref() {
        let mut p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        p1 *= &p2;
        assert_eq!(
            p1,
            Polynomial {
                coefficients: vec![gl4(3), gl4(10), gl4(13), gl4(10)],
            }
        );
    }

    #[test]
    fn test_multiply_no_polynomials() {
        assert_eq!(
            Polynomial::<GL4>::multiply_batch(&[]),
            Polynomial::default() + GL4::ONE
        );
    }

    #[test]
    fn test_multiply_one_polynomial() {
        let p = Polynomial {
            coefficients: vec![gl4(12), gl4(34)],
        };
        assert_eq!(Polynomial::multiply_batch(&[p.clone()]), p);
    }

    #[test]
    fn test_multiply_two_polynomials() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        let result = Polynomial {
            coefficients: vec![gl4(3), gl4(10), gl4(13), gl4(10)],
        };
        assert_eq!(
            Polynomial::multiply_batch(&[p1.clone(), p2.clone()]),
            result
        );
        assert_eq!(Polynomial::multiply_batch(&[p2, p1]), result);
    }

    #[test]
    fn test_multiply_three_polynomials() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        let p3 = Polynomial {
            coefficients: vec![gl4(6), gl4(7), gl4(8), gl4(9)],
        };
        let result = Polynomial {
            coefficients: vec![
                gl4(18),
                gl4(81),
                gl4(172),
                gl4(258),
                gl4(264),
                gl4(197),
                gl4(90),
            ],
        };
        assert_eq!(
            Polynomial::multiply_batch(&[p1.clone(), p2.clone(), p3.clone()]),
            result
        );
        assert_eq!(
            Polynomial::multiply_batch(&[p1.clone(), p3.clone(), p2.clone()]),
            result
        );
        assert_eq!(
            Polynomial::multiply_batch(&[p2.clone(), p1.clone(), p3.clone()]),
            result
        );
        assert_eq!(
            Polynomial::multiply_batch(&[p2.clone(), p3.clone(), p1.clone()]),
            result
        );
        assert_eq!(
            Polynomial::multiply_batch(&[p3.clone(), p1.clone(), p2.clone()]),
            result
        );
        assert_eq!(
            Polynomial::multiply_batch(&[p3.clone(), p2.clone(), p1.clone()]),
            result
        );
    }

    #[test]
    fn test_multiply_four_polynomials() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4)],
        };
        let p3 = Polynomial {
            coefficients: vec![gl4(5), gl4(6)],
        };
        let p4 = Polynomial {
            coefficients: vec![gl4(7), gl4(8)],
        };
        let result = Polynomial {
            coefficients: vec![gl4(105), gl4(596), gl4(1244), gl4(1136), gl4(384)],
        };
        assert_eq!(
            Polynomial::multiply_batch(&[p1.clone(), p2.clone(), p3.clone(), p4.clone()]),
            result
        );
        assert_eq!(
            Polynomial::multiply_batch(&[p1.clone(), p2.clone(), p4.clone(), p3.clone()]),
            result
        );
        assert_eq!(
            Polynomial::multiply_batch(&[p1.clone(), p3.clone(), p2.clone(), p4.clone()]),
            result
        );
        assert_eq!(
            Polynomial::multiply_batch(&[p1.clone(), p3.clone(), p4.clone(), p2.clone()]),
            result
        );
        // okay, not gonna try all permutations -- too much typing for too little gain.
    }

    #[test]
    fn test_product_empty() {
        let polynomials: Vec<Polynomial<GL4>> = vec![];
        assert_eq!(
            polynomials.into_iter().product::<Polynomial<GL4>>(),
            Polynomial::multiply_batch(&[])
        );
    }

    #[test]
    fn test_product_one_polynomial() {
        let p = Polynomial {
            coefficients: vec![gl4(12), gl4(34)],
        };
        assert_eq!(vec![p.clone()].into_iter().product::<Polynomial<GL4>>(), p);
    }

    #[test]
    fn test_product_several_polynomials() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        let p3 = Polynomial {
            coefficients: vec![gl4(6), gl4(7), gl4(8), gl4(9)],
        };
        assert_eq!(
            vec![p1.clone(), p2.clone(), p3.clone()]
                .into_iter()
                .product::<Polynomial<GL4>>(),
            Polynomial::multiply_batch(&[p1, p2, p3])
        );
    }

    #[test]
    fn test_product_ref_empty() {
        let polynomials: Vec<Polynomial<GL4>> = vec![];
        assert_eq!(
            polynomials.iter().product::<Polynomial<GL4>>(),
            Polynomial::multiply_batch(&[])
        );
    }

    #[test]
    fn test_product_ref_one_polynomial() {
        let p = Polynomial {
            coefficients: vec![gl4(12), gl4(34)],
        };
        assert_eq!([p.clone()].iter().product::<Polynomial<GL4>>(), p);
    }

    #[test]
    fn test_product_ref_several_polynomials() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        let p3 = Polynomial {
            coefficients: vec![gl4(6), gl4(7), gl4(8), gl4(9)],
        };
        let polynomials = [p1.clone(), p2.clone(), p3.clone()];
        assert_eq!(
            polynomials.iter().product::<Polynomial<GL4>>(),
            Polynomial::multiply_batch(&[p1, p2, p3])
        );
    }

    #[test]
    fn test_product_ref_consistent_with_product() {
        let p1 = Polynomial {
            coefficients: vec![gl4(1), gl4(2)],
        };
        let p2 = Polynomial {
            coefficients: vec![gl4(3), gl4(4), gl4(5)],
        };
        let polynomials = vec![p1, p2];
        assert_eq!(
            polynomials.iter().product::<Polynomial<GL4>>(),
            polynomials.into_iter().product::<Polynomial<GL4>>()
        );
    }

    #[test]
    fn test_divide_zero_by_zero() {
        let z = Polynomial {
            coefficients: vec![-gl4(1), gl4(0), gl4(0), gl4(0), gl4(1)],
        };
        assert_eq!(
            z.divide_by_zero(4).unwrap(),
            Polynomial {
                coefficients: vec![gl4(1)]
            }
        );
    }

    #[test]
    fn test_non_trivial_quotient1() {
        let ql = Polynomial::<GL4>::encode2(vec![gl4(0), gl4(0), gl4(1), gl4(1)]);
        let qr = Polynomial::<GL4>::encode2(vec![gl4(0), gl4(0), gl4(1), gl4(1)]);
        let qo = Polynomial::<GL4>::encode2(vec![-gl4(1); 4]);
        let qm = Polynomial::<GL4>::encode2(vec![gl4(1), gl4(1), gl4(0), gl4(0)]);
        let qc = Polynomial::<GL4>::encode2(vec![gl4(0); 4]);
        let l = Polynomial::<GL4>::encode2(vec![gl4(3), gl4(9), gl4(3), gl4(30)]);
        let r = Polynomial::<GL4>::encode2(vec![gl4(3), gl4(3), gl4(27), gl4(5)]);
        let o = Polynomial::<GL4>::encode2(vec![gl4(9), gl4(27), gl4(30), gl4(35)]);
        let lr = l.clone().multiply(r.clone());
        let p = ql.multiply(l) + qr.multiply(r) + qo.multiply(o) + qm.multiply(lr) + qc;
        let q = p.divide_by_zero(4).unwrap();
        assert_eq!(q.len(), 6);
        assert_eq!(q.degree_bound(), 6);
    }

    #[test]
    fn test_non_trivial_quotient2() {
        let ql = Polynomial::<GL4>::encode2(vec![gl4(0), gl4(0), gl4(1), gl4(1)]);
        let qr = Polynomial::<GL4>::encode2(vec![gl4(0), gl4(0), gl4(1), gl4(5)]);
        let qo = Polynomial::<GL4>::encode2(vec![-gl4(1); 4]);
        let qm = Polynomial::<GL4>::encode2(vec![gl4(1), gl4(1), gl4(0), gl4(0)]);
        let qc = Polynomial::<GL4>::encode2(vec![gl4(0); 4]);
        let l = Polynomial::<GL4>::encode2(vec![gl4(3), gl4(9), gl4(3), gl4(30)]);
        let r = Polynomial::<GL4>::encode2(vec![gl4(3), gl4(3), gl4(27), gl4(1)]);
        let o = Polynomial::<GL4>::encode2(vec![gl4(9), gl4(27), gl4(30), gl4(35)]);
        let lr = l.clone().multiply(r.clone());
        let p = ql.multiply(l) + qr.multiply(r) + qo.multiply(o) + qm.multiply(lr) + qc;
        let q = p.divide_by_zero(4).unwrap();
        assert_eq!(q.len(), 6);
        assert_eq!(q.degree_bound(), 6);
    }

    #[test]
    fn test_shift_domain2_1() {
        let values = vec![gl4(12), gl4(34), gl4(56), gl4(78)];
        let p = Polynomial::<GL4>::encode2(values);
        let shifted = p
            .clone()
            .shift_domain_by(GL::MULTIPLICATIVE_GENERATOR.into());
        assert_eq!(
            shifted.evaluate_on_two_adic_domain(0, 4),
            p.evaluate_on_two_adic_coset(0, 4)
        );
        assert_eq!(
            shifted.evaluate_on_two_adic_domain(1, 4),
            p.evaluate_on_two_adic_coset(1, 4)
        );
        assert_eq!(
            shifted.evaluate_on_two_adic_domain(2, 4),
            p.evaluate_on_two_adic_coset(2, 4)
        );
        assert_eq!(
            shifted.evaluate_on_two_adic_domain(3, 4),
            p.evaluate_on_two_adic_coset(3, 4)
        );
    }

    #[test]
    fn test_shift_domain2_2() {
        let values = vec![gl4(12), gl4(34), gl4(56), gl4(78)];
        let p = Polynomial::<GL4>::encode2(values);
        let shifted = p.clone().shift_domain();
        assert_eq!(
            shifted.evaluate_on_two_adic_domain(0, 4),
            p.evaluate_on_two_adic_coset(0, 4)
        );
        assert_eq!(
            shifted.evaluate_on_two_adic_domain(1, 4),
            p.evaluate_on_two_adic_coset(1, 4)
        );
        assert_eq!(
            shifted.evaluate_on_two_adic_domain(2, 4),
            p.evaluate_on_two_adic_coset(2, 4)
        );
        assert_eq!(
            shifted.evaluate_on_two_adic_domain(3, 4),
            p.evaluate_on_two_adic_coset(3, 4)
        );
    }

    #[test]
    fn test_shift_domain3() {
        let values = vec![bs(12), bs(34), bs(56)];
        let p = Polynomial::<BS>::encode3(values);
        let shifted = p.clone().shift_domain_by(BS::MULTIPLICATIVE_GENERATOR);
        assert_eq!(
            shifted.evaluate_on_three_adic_domain(0, 3),
            p.evaluate_on_three_adic_coset(0, 3)
        );
        assert_eq!(
            shifted.evaluate_on_three_adic_domain(1, 3),
            p.evaluate_on_three_adic_coset(1, 3)
        );
        assert_eq!(
            shifted.evaluate_on_three_adic_domain(2, 3),
            p.evaluate_on_three_adic_coset(2, 3)
        );
    }

    #[test]
    fn test_lde2_blowup2() {
        let values = vec![gl4(12), gl4(34), gl4(56), gl4(78)];
        let p = Polynomial::<GL4>::encode2(values);
        let lde = p.clone().lde2(8);
        assert_eq!(
            lde,
            vec![
                p.evaluate_on_two_adic_domain(0, 8),
                p.evaluate_on_two_adic_domain(1, 8),
                p.evaluate_on_two_adic_domain(2, 8),
                p.evaluate_on_two_adic_domain(3, 8),
                p.evaluate_on_two_adic_domain(4, 8),
                p.evaluate_on_two_adic_domain(5, 8),
                p.evaluate_on_two_adic_domain(6, 8),
                p.evaluate_on_two_adic_domain(7, 8),
            ]
        );
    }

    #[test]
    fn test_lde2_blowup4() {
        let values = vec![gl4(1), gl4(2), gl4(3), gl4(4)];
        let p = Polynomial::<GL4>::encode2(values);
        let lde = p.clone().lde2(16);
        assert_eq!(
            lde,
            vec![
                p.evaluate_on_two_adic_domain(0, 16),
                p.evaluate_on_two_adic_domain(1, 16),
                p.evaluate_on_two_adic_domain(2, 16),
                p.evaluate_on_two_adic_domain(3, 16),
                p.evaluate_on_two_adic_domain(4, 16),
                p.evaluate_on_two_adic_domain(5, 16),
                p.evaluate_on_two_adic_domain(6, 16),
                p.evaluate_on_two_adic_domain(7, 16),
                p.evaluate_on_two_adic_domain(8, 16),
                p.evaluate_on_two_adic_domain(9, 16),
                p.evaluate_on_two_adic_domain(10, 16),
                p.evaluate_on_two_adic_domain(11, 16),
                p.evaluate_on_two_adic_domain(12, 16),
                p.evaluate_on_two_adic_domain(13, 16),
                p.evaluate_on_two_adic_domain(14, 16),
                p.evaluate_on_two_adic_domain(15, 16),
            ]
        );
    }

    #[test]
    fn test_lde2_shorter_polynomial() {
        let values = vec![gl4(42), gl4(42)];
        let p = Polynomial::<GL4>::encode2(values);
        assert_eq!(p.len(), 1);
        assert_eq!(p.degree_bound(), 1);
        let lde = p.clone().lde2(4);
        assert_eq!(
            lde,
            vec![
                p.evaluate_on_two_adic_domain(0, 4),
                p.evaluate_on_two_adic_domain(1, 4),
                p.evaluate_on_two_adic_domain(2, 4),
                p.evaluate_on_two_adic_domain(3, 4),
            ]
        );
    }

    #[test]
    fn test_lde2_zero_polynomial() {
        let p = Polynomial::<GL4>::with_coefficients(vec![]);
        assert_eq!(p.lde2(2), vec![gl4(0), gl4(0)]);
    }

    #[test]
    fn test_lde2_trailing_zeros() {
        let p = Polynomial::with_coefficients(vec![gl4(12), gl4(34), gl4(0), gl4(0)]);
        assert_eq!(
            p.clone().lde2(8),
            vec![
                p.evaluate_on_two_adic_domain(0, 8),
                p.evaluate_on_two_adic_domain(1, 8),
                p.evaluate_on_two_adic_domain(2, 8),
                p.evaluate_on_two_adic_domain(3, 8),
                p.evaluate_on_two_adic_domain(4, 8),
                p.evaluate_on_two_adic_domain(5, 8),
                p.evaluate_on_two_adic_domain(6, 8),
                p.evaluate_on_two_adic_domain(7, 8),
            ]
        );
    }

    #[test]
    #[should_panic]
    fn test_lde2_domain_too_small() {
        let p = Polynomial::with_coefficients(vec![gl4(1), gl4(2), gl4(3), gl4(4)]);
        p.lde2(4);
    }

    #[test]
    fn test_low_degree_extender2_domain_size() {
        assert_eq!(
            LowDegreeExtender2::<GL4>::new(1, 1, GL::ONE).domain_size(),
            1
        );
        assert_eq!(
            LowDegreeExtender2::<GL4>::new(1, 8, GL::ONE).domain_size(),
            8
        );
        assert_eq!(
            LowDegreeExtender2::<GL4>::new(3, 8, GL::ONE).domain_size(),
            8
        );
        assert_eq!(
            LowDegreeExtender2::<GL4>::new(8, 8, GL::ONE).domain_size(),
            8
        );
        assert_eq!(
            LowDegreeExtender2::<GL4>::new(4, 16, GL::ONE).domain_size(),
            16
        );
    }

    /// Constructs a batch of polynomials with the given coefficients.
    fn make_batch<F: Field>(batch: &[&[u16]]) -> Vec<Polynomial<F>> {
        batch
            .iter()
            .map(|coefficients| {
                Polynomial::with_coefficients(coefficients.iter().copied().map(F::from).collect())
            })
            .collect()
    }

    /// Runs `extender` on a batch and returns the results in ascending index order.
    fn extend_sorted2<F: Field>(
        extender: &LowDegreeExtender2<F>,
        batch: &[Polynomial<F>],
    ) -> Vec<(usize, Vec<F>)> {
        let mut rows: Vec<(usize, Vec<F>)> = extender.extend(batch).collect();
        rows.sort_by_key(|&(index, _)| index);
        rows
    }

    /// Computes the results expected from [`extend_sorted2`] without using any FFTs.
    fn evaluate_on_coset2<F: Field>(
        batch: &[Polynomial<F>],
        domain_size: usize,
    ) -> Vec<(usize, Vec<F>)> {
        (0..domain_size)
            .map(|index| {
                let values = batch
                    .iter()
                    .map(|p| p.evaluate_on_two_adic_coset(index, domain_size))
                    .collect();
                (index, values)
            })
            .collect()
    }

    fn test_extend2_impl<F: Field>(degree_bound: usize, domain_size: usize, batch: &[&[u16]]) {
        let batch = make_batch::<F>(batch);
        let extender = LowDegreeExtender2::<F>::new(
            degree_bound,
            domain_size,
            F::BaseField::MULTIPLICATIVE_GENERATOR,
        );
        assert_eq!(
            extend_sorted2(&extender, &batch),
            evaluate_on_coset2(&batch, domain_size)
        );
    }

    fn test_extend2_all_fields(degree_bound: usize, domain_size: usize, batch: &[&[u16]]) {
        test_extend2_impl::<BS>(degree_bound, domain_size, batch);
        test_extend2_impl::<GL>(degree_bound, domain_size, batch);
        test_extend2_impl::<GL4>(degree_bound, domain_size, batch);
    }

    #[test]
    fn test_extend2_one_polynomial() {
        test_extend2_all_fields(1, 1, &[&[42]]);
        test_extend2_all_fields(1, 4, &[&[42]]);
        test_extend2_all_fields(2, 2, &[&[12, 34]]);
        test_extend2_all_fields(2, 16, &[&[12, 34]]);
        test_extend2_all_fields(4, 8, &[&[12, 34, 56, 78]]);
        test_extend2_all_fields(8, 8, &[&[1, 2, 3, 4, 5, 6, 7, 8]]);
        test_extend2_all_fields(8, 32, &[&[1, 2, 3, 4, 5, 6, 7, 8]]);
    }

    #[test]
    fn test_extend2_many_polynomials() {
        test_extend2_all_fields(4, 16, &[&[12, 34, 56, 78], &[9, 8, 7, 6], &[1, 2, 3, 4]]);
    }

    #[test]
    fn test_extend2_different_degrees() {
        test_extend2_all_fields(4, 16, &[&[], &[42], &[12, 34], &[1, 2, 3], &[9, 8, 7, 6]]);
    }

    #[test]
    fn test_extend2_degree_bound_not_a_power_of_two() {
        test_extend2_all_fields(3, 16, &[&[1, 2, 3], &[12, 34]]);
        test_extend2_all_fields(5, 16, &[&[1, 2, 3, 4, 5], &[12, 34]]);
    }

    #[test]
    fn test_extend2_zero_degree_bound() {
        test_extend2_all_fields(0, 4, &[&[], &[0, 0]]);
    }

    #[test]
    fn test_extend2_trailing_zeros() {
        test_extend2_all_fields(2, 8, &[&[12, 34, 0, 0, 0], &[0, 0, 0, 0, 0, 0, 0, 0, 0]]);
    }

    #[test]
    fn test_extend2_no_polynomials() {
        test_extend2_all_fields(2, 4, &[]);
    }

    #[test]
    fn test_extend2_matches_lde2() {
        let p = Polynomial::with_coefficients(vec![gl4(12), gl4(34), gl4(56), gl4(78)]);
        let extender = LowDegreeExtender2::<GL4>::new(4, 8, GL::MULTIPLICATIVE_GENERATOR);
        let rows = extend_sorted2(&extender, std::slice::from_ref(&p));
        let lde = p.shift_domain().lde2(8);
        assert_eq!(
            rows,
            vec![
                (0, vec![lde[0]]),
                (1, vec![lde[1]]),
                (2, vec![lde[2]]),
                (3, vec![lde[3]]),
                (4, vec![lde[4]]),
                (5, vec![lde[5]]),
                (6, vec![lde[6]]),
                (7, vec![lde[7]]),
            ]
        );
    }

    #[test]
    fn test_extend2_reuse_extender() {
        let batch1 = make_batch::<GL4>(&[&[12, 34, 56, 78]]);
        let batch2 = make_batch::<GL4>(&[&[9, 8, 7], &[6, 5]]);
        let extender = LowDegreeExtender2::<GL4>::new(4, 8, GL::MULTIPLICATIVE_GENERATOR);
        assert_eq!(
            extend_sorted2(&extender, &batch1),
            evaluate_on_coset2(&batch1, 8)
        );
        assert_eq!(
            extend_sorted2(&extender, &batch2),
            evaluate_on_coset2(&batch2, 8)
        );
    }

    #[test]
    #[should_panic]
    fn test_extend2_degree_too_high() {
        let batch = make_batch::<GL4>(&[&[1, 2, 3]]);
        let extender = LowDegreeExtender2::<GL4>::new(2, 8, GL::MULTIPLICATIVE_GENERATOR);
        let _ = extender.extend(&batch);
    }

    fn test_extend_one2_impl<F: Field>(
        degree_bound: usize,
        domain_size: usize,
        coefficients: &[u16],
    ) {
        let polynomial = make_batch::<F>(&[coefficients]).remove(0);
        let extender = LowDegreeExtender2::<F>::new(
            degree_bound,
            domain_size,
            F::BaseField::MULTIPLICATIVE_GENERATOR,
        );
        let mut values: Vec<(usize, F)> = extender.extend_one(&polynomial).collect();
        values.sort_by_key(|&(index, _)| index);
        let expected: Vec<(usize, F)> = (0..domain_size)
            .map(|index| {
                let value = polynomial.evaluate_on_two_adic_coset(index, domain_size);
                (index, value)
            })
            .collect();
        assert_eq!(values, expected);
    }

    fn test_extend_one2_all_fields(degree_bound: usize, domain_size: usize, coefficients: &[u16]) {
        test_extend_one2_impl::<BS>(degree_bound, domain_size, coefficients);
        test_extend_one2_impl::<GL>(degree_bound, domain_size, coefficients);
        test_extend_one2_impl::<GL4>(degree_bound, domain_size, coefficients);
    }

    #[test]
    fn test_extend_one2() {
        test_extend_one2_all_fields(1, 1, &[42]);
        test_extend_one2_all_fields(1, 4, &[42]);
        test_extend_one2_all_fields(2, 16, &[12, 34]);
        test_extend_one2_all_fields(4, 8, &[12, 34, 56, 78]);
        test_extend_one2_all_fields(8, 8, &[1, 2, 3, 4, 5, 6, 7, 8]);
        test_extend_one2_all_fields(8, 32, &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn test_extend_one2_degree_bound_not_a_power_of_two() {
        test_extend_one2_all_fields(3, 16, &[1, 2, 3]);
        test_extend_one2_all_fields(5, 16, &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_extend_one2_low_degree() {
        test_extend_one2_all_fields(4, 16, &[]);
        test_extend_one2_all_fields(4, 16, &[42]);
        test_extend_one2_all_fields(4, 16, &[12, 34]);
    }

    #[test]
    fn test_extend_one2_zero_degree_bound() {
        test_extend_one2_all_fields(0, 4, &[]);
        test_extend_one2_all_fields(0, 4, &[0, 0]);
    }

    #[test]
    fn test_extend_one2_trailing_zeros() {
        test_extend_one2_all_fields(2, 8, &[12, 34, 0, 0, 0]);
    }

    #[test]
    fn test_extend_one2_matches_extend() {
        let batch = make_batch::<GL4>(&[&[12, 34, 56, 78]]);
        let extender = LowDegreeExtender2::<GL4>::new(4, 16, GL::MULTIPLICATIVE_GENERATOR);
        let values: Vec<(usize, Vec<GL4>)> = extender
            .extend_one(&batch[0])
            .map(|(index, value)| (index, vec![value]))
            .collect();
        let rows: Vec<(usize, Vec<GL4>)> = extender.extend(&batch).collect();
        assert_eq!(values, rows);
    }

    #[test]
    #[should_panic]
    fn test_extend_one2_degree_too_high() {
        let batch = make_batch::<GL4>(&[&[1, 2, 3]]);
        let extender = LowDegreeExtender2::<GL4>::new(2, 8, GL::MULTIPLICATIVE_GENERATOR);
        let _ = extender.extend_one(&batch[0]);
    }

    fn test_extend2_with_shift_impl<F: Field>(shift: u16) {
        let shift = F::BaseField::from(shift);
        let batch = make_batch::<F>(&[&[12, 34, 56, 78]]);
        let extender = LowDegreeExtender2::<F>::new(4, 8, shift);
        let mut values: Vec<(usize, F)> = extender.extend_one(&batch[0]).collect();
        values.sort_by_key(|&(index, _)| index);
        let evaluate =
            |index| batch[0].evaluate((shift * Polynomial::<F>::domain_element2(index, 8)).into());
        assert_eq!(
            values,
            vec![
                (0, evaluate(0)),
                (1, evaluate(1)),
                (2, evaluate(2)),
                (3, evaluate(3)),
                (4, evaluate(4)),
                (5, evaluate(5)),
                (6, evaluate(6)),
                (7, evaluate(7)),
            ]
        );
        assert_eq!(
            extend_sorted2(&extender, &batch),
            vec![
                (0, vec![evaluate(0)]),
                (1, vec![evaluate(1)]),
                (2, vec![evaluate(2)]),
                (3, vec![evaluate(3)]),
                (4, vec![evaluate(4)]),
                (5, vec![evaluate(5)]),
                (6, vec![evaluate(6)]),
                (7, vec![evaluate(7)]),
            ]
        );
    }

    #[test]
    fn test_extend2_with_shift() {
        test_extend2_with_shift_impl::<BS>(1);
        test_extend2_with_shift_impl::<BS>(42);
        test_extend2_with_shift_impl::<GL>(1);
        test_extend2_with_shift_impl::<GL>(42);
        test_extend2_with_shift_impl::<GL4>(1);
        test_extend2_with_shift_impl::<GL4>(42);
    }

    #[test]
    #[should_panic]
    fn test_low_degree_extender2_zero_shift() {
        LowDegreeExtender2::<BS>::new(2, 8, BS::ZERO);
    }

    #[test]
    #[should_panic]
    fn test_low_degree_extender2_domain_too_small() {
        LowDegreeExtender2::<GL4>::new(5, 4, GL::MULTIPLICATIVE_GENERATOR);
    }

    #[test]
    fn test_lde3_blowup3() {
        let values = vec![bs(12), bs(34), bs(56)];
        let p = Polynomial::<BS>::encode3(values);
        let lde = p.clone().lde3(9);
        assert_eq!(
            lde,
            vec![
                p.evaluate_on_three_adic_domain(0, 9),
                p.evaluate_on_three_adic_domain(1, 9),
                p.evaluate_on_three_adic_domain(2, 9),
                p.evaluate_on_three_adic_domain(3, 9),
                p.evaluate_on_three_adic_domain(4, 9),
                p.evaluate_on_three_adic_domain(5, 9),
                p.evaluate_on_three_adic_domain(6, 9),
                p.evaluate_on_three_adic_domain(7, 9),
                p.evaluate_on_three_adic_domain(8, 9),
            ]
        );
    }

    #[test]
    fn test_lde3_blowup9() {
        let values = vec![bs(1), bs(2), bs(3)];
        let p = Polynomial::<BS>::encode3(values);
        let lde = p.clone().lde3(27);
        assert_eq!(
            lde,
            vec![
                p.evaluate_on_three_adic_domain(0, 27),
                p.evaluate_on_three_adic_domain(1, 27),
                p.evaluate_on_three_adic_domain(2, 27),
                p.evaluate_on_three_adic_domain(3, 27),
                p.evaluate_on_three_adic_domain(4, 27),
                p.evaluate_on_three_adic_domain(5, 27),
                p.evaluate_on_three_adic_domain(6, 27),
                p.evaluate_on_three_adic_domain(7, 27),
                p.evaluate_on_three_adic_domain(8, 27),
                p.evaluate_on_three_adic_domain(9, 27),
                p.evaluate_on_three_adic_domain(10, 27),
                p.evaluate_on_three_adic_domain(11, 27),
                p.evaluate_on_three_adic_domain(12, 27),
                p.evaluate_on_three_adic_domain(13, 27),
                p.evaluate_on_three_adic_domain(14, 27),
                p.evaluate_on_three_adic_domain(15, 27),
                p.evaluate_on_three_adic_domain(16, 27),
                p.evaluate_on_three_adic_domain(17, 27),
                p.evaluate_on_three_adic_domain(18, 27),
                p.evaluate_on_three_adic_domain(19, 27),
                p.evaluate_on_three_adic_domain(20, 27),
                p.evaluate_on_three_adic_domain(21, 27),
                p.evaluate_on_three_adic_domain(22, 27),
                p.evaluate_on_three_adic_domain(23, 27),
                p.evaluate_on_three_adic_domain(24, 27),
                p.evaluate_on_three_adic_domain(25, 27),
                p.evaluate_on_three_adic_domain(26, 27),
            ]
        );
    }

    #[test]
    fn test_lde3_nine_values_blowup3() {
        let values = (1u64..=9).map(BS::from).collect();
        let p = Polynomial::<BS>::encode3(values);
        let lde = p.clone().lde3(27);
        assert_eq!(
            lde,
            vec![
                p.evaluate_on_three_adic_domain(0, 27),
                p.evaluate_on_three_adic_domain(1, 27),
                p.evaluate_on_three_adic_domain(2, 27),
                p.evaluate_on_three_adic_domain(3, 27),
                p.evaluate_on_three_adic_domain(4, 27),
                p.evaluate_on_three_adic_domain(5, 27),
                p.evaluate_on_three_adic_domain(6, 27),
                p.evaluate_on_three_adic_domain(7, 27),
                p.evaluate_on_three_adic_domain(8, 27),
                p.evaluate_on_three_adic_domain(9, 27),
                p.evaluate_on_three_adic_domain(10, 27),
                p.evaluate_on_three_adic_domain(11, 27),
                p.evaluate_on_three_adic_domain(12, 27),
                p.evaluate_on_three_adic_domain(13, 27),
                p.evaluate_on_three_adic_domain(14, 27),
                p.evaluate_on_three_adic_domain(15, 27),
                p.evaluate_on_three_adic_domain(16, 27),
                p.evaluate_on_three_adic_domain(17, 27),
                p.evaluate_on_three_adic_domain(18, 27),
                p.evaluate_on_three_adic_domain(19, 27),
                p.evaluate_on_three_adic_domain(20, 27),
                p.evaluate_on_three_adic_domain(21, 27),
                p.evaluate_on_three_adic_domain(22, 27),
                p.evaluate_on_three_adic_domain(23, 27),
                p.evaluate_on_three_adic_domain(24, 27),
                p.evaluate_on_three_adic_domain(25, 27),
                p.evaluate_on_three_adic_domain(26, 27),
            ]
        );
    }

    #[test]
    fn test_lde3_shorter_poly() {
        let values = vec![bs(7), bs(7), bs(7)];
        let p = Polynomial::<BS>::encode3(values);
        assert_eq!(p.len(), 1);
        assert_eq!(p.degree_bound(), 1);
        let lde = p.clone().lde3(9);
        assert_eq!(
            lde,
            vec![
                p.evaluate_on_three_adic_domain(0, 9),
                p.evaluate_on_three_adic_domain(1, 9),
                p.evaluate_on_three_adic_domain(2, 9),
                p.evaluate_on_three_adic_domain(3, 9),
                p.evaluate_on_three_adic_domain(4, 9),
                p.evaluate_on_three_adic_domain(5, 9),
                p.evaluate_on_three_adic_domain(6, 9),
                p.evaluate_on_three_adic_domain(7, 9),
                p.evaluate_on_three_adic_domain(8, 9),
            ]
        );
    }

    #[test]
    fn test_lde3_zero_polynomial() {
        let p = Polynomial::<BS>::with_coefficients(vec![]);
        assert_eq!(p.lde3(3), vec![bs(0), bs(0), bs(0)]);
    }

    #[test]
    fn test_lde3_trailing_zeros() {
        let p = Polynomial::with_coefficients(vec![bs(12), bs(34), bs(0), bs(0)]);
        assert_eq!(
            p.clone().lde3(9),
            vec![
                p.evaluate_on_three_adic_domain(0, 9),
                p.evaluate_on_three_adic_domain(1, 9),
                p.evaluate_on_three_adic_domain(2, 9),
                p.evaluate_on_three_adic_domain(3, 9),
                p.evaluate_on_three_adic_domain(4, 9),
                p.evaluate_on_three_adic_domain(5, 9),
                p.evaluate_on_three_adic_domain(6, 9),
                p.evaluate_on_three_adic_domain(7, 9),
                p.evaluate_on_three_adic_domain(8, 9),
            ]
        );
    }

    #[test]
    #[should_panic]
    fn test_lde3_domain_too_small() {
        let p = Polynomial::with_coefficients(vec![bs(1), bs(2), bs(3)]);
        p.lde3(3);
    }

    #[test]
    fn test_low_degree_extender3_domain_size() {
        assert_eq!(
            LowDegreeExtender3::<BS>::new(1, 1, BS::ONE).domain_size(),
            1
        );
        assert_eq!(
            LowDegreeExtender3::<BS>::new(1, 9, BS::ONE).domain_size(),
            9
        );
        assert_eq!(
            LowDegreeExtender3::<BS>::new(2, 9, BS::ONE).domain_size(),
            9
        );
        assert_eq!(
            LowDegreeExtender3::<BS>::new(9, 9, BS::ONE).domain_size(),
            9
        );
        assert_eq!(
            LowDegreeExtender3::<BS>::new(3, 27, BS::ONE).domain_size(),
            27
        );
    }

    /// Runs `extender` on a batch and returns the results in ascending index order.
    fn extend_sorted3(
        extender: &LowDegreeExtender3<BS>,
        batch: &[Polynomial<BS>],
    ) -> Vec<(usize, Vec<BS>)> {
        let mut rows: Vec<(usize, Vec<BS>)> = extender.extend(batch).collect();
        rows.sort_by_key(|&(index, _)| index);
        rows
    }

    /// Computes the results expected from [`extend_sorted3`] without using any FFTs.
    fn evaluate_on_coset3(batch: &[Polynomial<BS>], domain_size: usize) -> Vec<(usize, Vec<BS>)> {
        (0..domain_size)
            .map(|index| {
                let values = batch
                    .iter()
                    .map(|p| p.evaluate_on_three_adic_coset(index, domain_size))
                    .collect();
                (index, values)
            })
            .collect()
    }

    fn test_extend3_impl(degree_bound: usize, domain_size: usize, batch: &[&[u16]]) {
        let batch = make_batch::<BS>(batch);
        let extender =
            LowDegreeExtender3::<BS>::new(degree_bound, domain_size, BS::MULTIPLICATIVE_GENERATOR);
        assert_eq!(
            extend_sorted3(&extender, &batch),
            evaluate_on_coset3(&batch, domain_size)
        );
    }

    #[test]
    fn test_extend3_one_polynomial() {
        test_extend3_impl(1, 1, &[&[42]]);
        test_extend3_impl(1, 9, &[&[42]]);
        test_extend3_impl(3, 3, &[&[12, 34, 56]]);
        test_extend3_impl(3, 27, &[&[12, 34, 56]]);
        test_extend3_impl(9, 9, &[&[1, 2, 3, 4, 5, 6, 7, 8, 9]]);
        test_extend3_impl(9, 81, &[&[1, 2, 3, 4, 5, 6, 7, 8, 9]]);
    }

    #[test]
    fn test_extend3_many_layers() {
        test_extend3_impl(
            27,
            81,
            &[&[
                12, 34, 56, 78, 90, 11, 22, 33, 44, 55, 66, 77, 88, 99, 13, 17, 19, 23, 29, 31, 37,
                41, 43, 47, 53, 59, 61,
            ]],
        );
    }

    #[test]
    fn test_extend3_many_polynomials() {
        test_extend3_impl(3, 27, &[&[12, 34, 56], &[9, 8, 7], &[1, 2, 3]]);
    }

    #[test]
    fn test_extend3_different_degrees() {
        test_extend3_impl(4, 27, &[&[], &[42], &[12, 34], &[1, 2, 3], &[9, 8, 7, 6]]);
    }

    #[test]
    fn test_extend3_degree_bound_not_a_power_of_three() {
        test_extend3_impl(2, 27, &[&[12, 34], &[56]]);
        test_extend3_impl(5, 27, &[&[1, 2, 3, 4, 5], &[12, 34]]);
    }

    #[test]
    fn test_extend3_zero_degree_bound() {
        test_extend3_impl(0, 9, &[&[], &[0, 0]]);
    }

    #[test]
    fn test_extend3_trailing_zeros() {
        test_extend3_impl(3, 9, &[&[12, 34, 0, 0, 0], &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]);
    }

    #[test]
    fn test_extend3_no_polynomials() {
        test_extend3_impl(3, 9, &[]);
    }

    #[test]
    fn test_extend3_matches_lde3() {
        let p = Polynomial::with_coefficients(vec![bs(12), bs(34), bs(56)]);
        let extender = LowDegreeExtender3::<BS>::new(3, 9, BS::MULTIPLICATIVE_GENERATOR);
        let rows = extend_sorted3(&extender, std::slice::from_ref(&p));
        let lde = p.shift_domain().lde3(9);
        assert_eq!(
            rows,
            vec![
                (0, vec![lde[0]]),
                (1, vec![lde[1]]),
                (2, vec![lde[2]]),
                (3, vec![lde[3]]),
                (4, vec![lde[4]]),
                (5, vec![lde[5]]),
                (6, vec![lde[6]]),
                (7, vec![lde[7]]),
                (8, vec![lde[8]]),
            ]
        );
    }

    #[test]
    fn test_extend3_reuse_extender() {
        let batch1 = make_batch::<BS>(&[&[12, 34, 56]]);
        let batch2 = make_batch::<BS>(&[&[9, 8], &[7, 6, 5]]);
        let extender = LowDegreeExtender3::<BS>::new(3, 9, BS::MULTIPLICATIVE_GENERATOR);
        assert_eq!(
            extend_sorted3(&extender, &batch1),
            evaluate_on_coset3(&batch1, 9)
        );
        assert_eq!(
            extend_sorted3(&extender, &batch2),
            evaluate_on_coset3(&batch2, 9)
        );
    }

    #[test]
    #[should_panic]
    fn test_extend3_degree_too_high() {
        let batch = make_batch::<BS>(&[&[1, 2, 3, 4]]);
        let extender = LowDegreeExtender3::<BS>::new(3, 9, BS::MULTIPLICATIVE_GENERATOR);
        let _ = extender.extend(&batch);
    }

    fn test_extend_one3_impl(degree_bound: usize, domain_size: usize, coefficients: &[u16]) {
        let polynomial = make_batch::<BS>(&[coefficients]).remove(0);
        let extender =
            LowDegreeExtender3::<BS>::new(degree_bound, domain_size, BS::MULTIPLICATIVE_GENERATOR);
        let mut values: Vec<(usize, BS)> = extender.extend_one(&polynomial).collect();
        values.sort_by_key(|&(index, _)| index);
        let expected: Vec<(usize, BS)> = (0..domain_size)
            .map(|index| {
                let value = polynomial.evaluate_on_three_adic_coset(index, domain_size);
                (index, value)
            })
            .collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn test_extend_one3() {
        test_extend_one3_impl(1, 1, &[42]);
        test_extend_one3_impl(1, 9, &[42]);
        test_extend_one3_impl(3, 27, &[12, 34, 56]);
        test_extend_one3_impl(9, 9, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        test_extend_one3_impl(9, 81, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_extend_one3_degree_bound_not_a_power_of_three() {
        test_extend_one3_impl(2, 27, &[12, 34]);
        test_extend_one3_impl(5, 27, &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_extend_one3_low_degree() {
        test_extend_one3_impl(9, 27, &[]);
        test_extend_one3_impl(9, 27, &[42]);
        test_extend_one3_impl(9, 27, &[12, 34]);
    }

    #[test]
    fn test_extend_one3_zero_degree_bound() {
        test_extend_one3_impl(0, 9, &[]);
        test_extend_one3_impl(0, 9, &[0, 0]);
    }

    #[test]
    fn test_extend_one3_trailing_zeros() {
        test_extend_one3_impl(3, 9, &[12, 34, 0, 0, 0]);
    }

    #[test]
    fn test_extend_one3_matches_extend() {
        let batch = make_batch::<BS>(&[&[12, 34, 56]]);
        let extender = LowDegreeExtender3::<BS>::new(3, 27, BS::MULTIPLICATIVE_GENERATOR);
        let values: Vec<(usize, Vec<BS>)> = extender
            .extend_one(&batch[0])
            .map(|(index, value)| (index, vec![value]))
            .collect();
        let rows: Vec<(usize, Vec<BS>)> = extender.extend(&batch).collect();
        assert_eq!(values, rows);
    }

    #[test]
    #[should_panic]
    fn test_extend_one3_degree_too_high() {
        let batch = make_batch::<BS>(&[&[1, 2, 3, 4]]);
        let extender = LowDegreeExtender3::<BS>::new(3, 9, BS::MULTIPLICATIVE_GENERATOR);
        let _ = extender.extend_one(&batch[0]);
    }

    fn test_extend3_with_shift_impl(shift: u16) {
        let shift = BS::from(shift);
        let batch = make_batch::<BS>(&[&[12, 34, 56]]);
        let extender = LowDegreeExtender3::<BS>::new(3, 9, shift);
        let mut values: Vec<(usize, BS)> = extender.extend_one(&batch[0]).collect();
        values.sort_by_key(|&(index, _)| index);
        let evaluate =
            |index| batch[0].evaluate(shift * Polynomial::<BS>::domain_element3(index, 9));
        assert_eq!(
            values,
            vec![
                (0, evaluate(0)),
                (1, evaluate(1)),
                (2, evaluate(2)),
                (3, evaluate(3)),
                (4, evaluate(4)),
                (5, evaluate(5)),
                (6, evaluate(6)),
                (7, evaluate(7)),
                (8, evaluate(8)),
            ]
        );
        assert_eq!(
            extend_sorted3(&extender, &batch),
            vec![
                (0, vec![evaluate(0)]),
                (1, vec![evaluate(1)]),
                (2, vec![evaluate(2)]),
                (3, vec![evaluate(3)]),
                (4, vec![evaluate(4)]),
                (5, vec![evaluate(5)]),
                (6, vec![evaluate(6)]),
                (7, vec![evaluate(7)]),
                (8, vec![evaluate(8)]),
            ]
        );
    }

    #[test]
    fn test_extend3_with_shift() {
        test_extend3_with_shift_impl(1);
        test_extend3_with_shift_impl(42);
    }

    #[test]
    #[should_panic]
    fn test_low_degree_extender3_zero_shift() {
        LowDegreeExtender3::<BS>::new(3, 9, BS::ZERO);
    }

    #[test]
    #[should_panic]
    fn test_low_degree_extender3_domain_too_small() {
        LowDegreeExtender3::<BS>::new(4, 3, BS::MULTIPLICATIVE_GENERATOR);
    }

    #[test]
    fn test_fold2_degree_zero() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(5)]);
        assert_eq!(p.clone().fold2(gl4(2)).take(), vec![gl4(5)]);
        assert_eq!(p.fold2(gl4(3)).take(), vec![gl4(5)]);
    }

    #[test]
    fn test_fold2_degree_one() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(2), gl4(3)]);
        assert_eq!(p.clone().fold2(gl4(2)).take(), vec![gl4(8)]);
        assert_eq!(p.fold2(gl4(3)).take(), vec![gl4(11)]);
    }

    #[test]
    fn test_fold2_degree_two() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3)]);
        assert_eq!(p.clone().fold2(gl4(2)).take(), vec![gl4(5), gl4(3)],);
        assert_eq!(p.fold2(gl4(3)).take(), vec![gl4(7), gl4(3)],);
    }

    #[test]
    fn test_fold2_degree_three() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3), gl4(4)]);
        assert_eq!(p.clone().fold2(gl4(2)).take(), vec![gl4(5), gl4(11)],);
        assert_eq!(p.fold2(gl4(3)).take(), vec![gl4(7), gl4(15)],);
    }

    #[test]
    fn test_fold3_degree_zero() {
        let p = Polynomial::<BS>::with_coefficients(vec![bs(5)]);
        assert_eq!(p.clone().fold3(bs(2)).take(), vec![bs(5)]);
        assert_eq!(p.fold3(bs(3)).take(), vec![bs(5)]);
    }

    #[test]
    fn test_fold3_degree_two() {
        let p = Polynomial::<BS>::with_coefficients(vec![bs(1), bs(2), bs(3)]);
        assert_eq!(p.clone().fold3(bs(2)).take(), vec![bs(17)]);
        assert_eq!(p.fold3(bs(3)).take(), vec![bs(34)]);
    }

    #[test]
    fn test_fold3_degree_three() {
        let p = Polynomial::<BS>::with_coefficients(vec![bs(1), bs(2), bs(3), bs(4)]);
        assert_eq!(p.clone().fold3(bs(2)).take(), vec![bs(17), bs(4)],);
        assert_eq!(p.fold3(bs(3)).take(), vec![bs(34), bs(4)],);
    }

    #[test]
    fn test_fold3_degree_five() {
        let p = Polynomial::<BS>::with_coefficients(vec![bs(1), bs(2), bs(3), bs(4), bs(5), bs(6)]);
        assert_eq!(p.clone().fold3(bs(2)).take(), vec![bs(17), bs(38)],);
        assert_eq!(p.fold3(bs(3)).take(), vec![bs(34), bs(73)],);
    }

    #[test]
    fn test_multiply_values2_same_constant() {
        let lhs = vec![gl4(42), gl4(42)];
        let rhs = vec![gl4(42), gl4(42)];
        let result = Polynomial::<GL4>::multiply_values2(lhs, rhs);
        assert_eq!(result, vec![gl4(1764)]);
    }

    #[test]
    fn test_multiply_values2_different_constants() {
        let lhs = vec![gl4(3), gl4(3)];
        let rhs = vec![gl4(7), gl4(7)];
        let result = Polynomial::<GL4>::multiply_values2(lhs, rhs);
        assert_eq!(result, vec![gl4(21)]);
    }

    #[test]
    fn test_multiply_values2_two_linear_polynomials() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let q = Polynomial::<GL4>::with_coefficients(vec![gl4(3), gl4(4)]);
        let lhs = vec![
            p.evaluate_on_two_adic_domain(0, 2),
            p.evaluate_on_two_adic_domain(1, 2),
        ];
        let rhs = vec![
            q.evaluate_on_two_adic_domain(0, 2),
            q.evaluate_on_two_adic_domain(1, 2),
        ];
        let product = p.multiply(q);
        let result = Polynomial::<GL4>::multiply_values2(lhs, rhs);
        assert_eq!(
            result,
            vec![
                product.evaluate_on_two_adic_domain(0, 4),
                product.evaluate_on_two_adic_domain(1, 4),
                product.evaluate_on_two_adic_domain(2, 4),
                product.evaluate_on_two_adic_domain(3, 4),
            ]
        );
    }

    #[test]
    fn test_multiply_values2_four_values() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3), gl4(4)]);
        let q = Polynomial::<GL4>::with_coefficients(vec![gl4(5), gl4(6), gl4(7), gl4(8)]);
        let lhs = vec![
            p.evaluate_on_two_adic_domain(0, 4),
            p.evaluate_on_two_adic_domain(1, 4),
            p.evaluate_on_two_adic_domain(2, 4),
            p.evaluate_on_two_adic_domain(3, 4),
        ];
        let rhs = vec![
            q.evaluate_on_two_adic_domain(0, 4),
            q.evaluate_on_two_adic_domain(1, 4),
            q.evaluate_on_two_adic_domain(2, 4),
            q.evaluate_on_two_adic_domain(3, 4),
        ];
        let product = p.multiply(q);
        let result = Polynomial::<GL4>::multiply_values2(lhs, rhs);
        assert_eq!(
            result,
            vec![
                product.evaluate_on_two_adic_domain(0, 8),
                product.evaluate_on_two_adic_domain(1, 8),
                product.evaluate_on_two_adic_domain(2, 8),
                product.evaluate_on_two_adic_domain(3, 8),
                product.evaluate_on_two_adic_domain(4, 8),
                product.evaluate_on_two_adic_domain(5, 8),
                product.evaluate_on_two_adic_domain(6, 8),
                product.evaluate_on_two_adic_domain(7, 8),
            ]
        );
    }

    #[test]
    fn test_multiply_values2_commutative() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2)]);
        let q = Polynomial::<GL4>::with_coefficients(vec![gl4(3), gl4(4)]);
        let values_p = vec![
            p.evaluate_on_two_adic_domain(0, 2),
            p.evaluate_on_two_adic_domain(1, 2),
        ];
        let values_q = vec![
            q.evaluate_on_two_adic_domain(0, 2),
            q.evaluate_on_two_adic_domain(1, 2),
        ];
        let result_pq = Polynomial::<GL4>::multiply_values2(values_p.clone(), values_q.clone());
        let result_qp = Polynomial::<GL4>::multiply_values2(values_q, values_p);
        assert_eq!(result_pq, result_qp);
    }

    #[test]
    fn test_multiply_values2_round_trip() {
        let p = Polynomial::<GL4>::with_coefficients(vec![gl4(1), gl4(2), gl4(3), gl4(4)]);
        let q = Polynomial::<GL4>::with_coefficients(vec![gl4(5), gl4(6), gl4(7), gl4(8)]);
        let lhs = vec![
            p.evaluate_on_two_adic_domain(0, 4),
            p.evaluate_on_two_adic_domain(1, 4),
            p.evaluate_on_two_adic_domain(2, 4),
            p.evaluate_on_two_adic_domain(3, 4),
        ];
        let rhs = vec![
            q.evaluate_on_two_adic_domain(0, 4),
            q.evaluate_on_two_adic_domain(1, 4),
            q.evaluate_on_two_adic_domain(2, 4),
            q.evaluate_on_two_adic_domain(3, 4),
        ];
        let product = p.clone().multiply(q.clone());
        let result = Polynomial::<GL4>::encode2(Polynomial::multiply_values2(lhs, rhs));
        assert_eq!(result, product);
    }

    #[test]
    fn test_multiply_values3_same_constant() {
        let lhs = vec![bs(42), bs(42), bs(42)];
        let rhs = vec![bs(42), bs(42), bs(42)];
        let result = Polynomial::<BS>::multiply_values3(lhs, rhs);
        assert_eq!(result, vec![bs(1764)]);
    }

    #[test]
    fn test_multiply_values3_different_constants() {
        let lhs = vec![bs(3), bs(3), bs(3)];
        let rhs = vec![bs(7), bs(7), bs(7)];
        let result = Polynomial::<BS>::multiply_values3(lhs, rhs);
        assert_eq!(result, vec![bs(21)]);
    }

    #[test]
    fn test_multiply_values3_two_linear_polynomials() {
        let p = Polynomial::<BS>::with_coefficients(vec![bs(1), bs(2)]);
        let q = Polynomial::<BS>::with_coefficients(vec![bs(3), bs(4)]);
        let lhs = vec![
            p.evaluate_on_three_adic_domain(0, 3),
            p.evaluate_on_three_adic_domain(1, 3),
            p.evaluate_on_three_adic_domain(2, 3),
        ];
        let rhs = vec![
            q.evaluate_on_three_adic_domain(0, 3),
            q.evaluate_on_three_adic_domain(1, 3),
            q.evaluate_on_three_adic_domain(2, 3),
        ];
        let product = p.multiply(q);
        let result = Polynomial::<BS>::multiply_values3(lhs, rhs);
        assert_eq!(
            result,
            vec![
                product.evaluate_on_three_adic_domain(0, 3),
                product.evaluate_on_three_adic_domain(1, 3),
                product.evaluate_on_three_adic_domain(2, 3),
            ]
        );
    }

    #[test]
    fn test_multiply_values3_nine_values() {
        let p = Polynomial::<BS>::with_coefficients(vec![
            bs(1),
            bs(2),
            bs(3),
            bs(4),
            bs(5),
            bs(6),
            bs(7),
            bs(8),
            bs(9),
        ]);
        let q = Polynomial::<BS>::with_coefficients(vec![
            bs(10),
            bs(11),
            bs(12),
            bs(13),
            bs(14),
            bs(15),
            bs(16),
            bs(17),
            bs(18),
        ]);
        let lhs = vec![
            p.evaluate_on_three_adic_domain(0, 9),
            p.evaluate_on_three_adic_domain(1, 9),
            p.evaluate_on_three_adic_domain(2, 9),
            p.evaluate_on_three_adic_domain(3, 9),
            p.evaluate_on_three_adic_domain(4, 9),
            p.evaluate_on_three_adic_domain(5, 9),
            p.evaluate_on_three_adic_domain(6, 9),
            p.evaluate_on_three_adic_domain(7, 9),
            p.evaluate_on_three_adic_domain(8, 9),
        ];
        let rhs = vec![
            q.evaluate_on_three_adic_domain(0, 9),
            q.evaluate_on_three_adic_domain(1, 9),
            q.evaluate_on_three_adic_domain(2, 9),
            q.evaluate_on_three_adic_domain(3, 9),
            q.evaluate_on_three_adic_domain(4, 9),
            q.evaluate_on_three_adic_domain(5, 9),
            q.evaluate_on_three_adic_domain(6, 9),
            q.evaluate_on_three_adic_domain(7, 9),
            q.evaluate_on_three_adic_domain(8, 9),
        ];
        let product = p.multiply(q);
        let result = Polynomial::<BS>::multiply_values3(lhs, rhs);
        assert_eq!(
            result,
            vec![
                product.evaluate_on_three_adic_domain(0, 27),
                product.evaluate_on_three_adic_domain(1, 27),
                product.evaluate_on_three_adic_domain(2, 27),
                product.evaluate_on_three_adic_domain(3, 27),
                product.evaluate_on_three_adic_domain(4, 27),
                product.evaluate_on_three_adic_domain(5, 27),
                product.evaluate_on_three_adic_domain(6, 27),
                product.evaluate_on_three_adic_domain(7, 27),
                product.evaluate_on_three_adic_domain(8, 27),
                product.evaluate_on_three_adic_domain(9, 27),
                product.evaluate_on_three_adic_domain(10, 27),
                product.evaluate_on_three_adic_domain(11, 27),
                product.evaluate_on_three_adic_domain(12, 27),
                product.evaluate_on_three_adic_domain(13, 27),
                product.evaluate_on_three_adic_domain(14, 27),
                product.evaluate_on_three_adic_domain(15, 27),
                product.evaluate_on_three_adic_domain(16, 27),
                product.evaluate_on_three_adic_domain(17, 27),
                product.evaluate_on_three_adic_domain(18, 27),
                product.evaluate_on_three_adic_domain(19, 27),
                product.evaluate_on_three_adic_domain(20, 27),
                product.evaluate_on_three_adic_domain(21, 27),
                product.evaluate_on_three_adic_domain(22, 27),
                product.evaluate_on_three_adic_domain(23, 27),
                product.evaluate_on_three_adic_domain(24, 27),
                product.evaluate_on_three_adic_domain(25, 27),
                product.evaluate_on_three_adic_domain(26, 27),
            ]
        );
    }

    #[test]
    fn test_multiply_values3_commutative() {
        let p = Polynomial::<BS>::with_coefficients(vec![bs(1), bs(2)]);
        let q = Polynomial::<BS>::with_coefficients(vec![bs(3), bs(4)]);
        let values_p = vec![
            p.evaluate_on_three_adic_domain(0, 3),
            p.evaluate_on_three_adic_domain(1, 3),
            p.evaluate_on_three_adic_domain(2, 3),
        ];
        let values_q = vec![
            q.evaluate_on_three_adic_domain(0, 3),
            q.evaluate_on_three_adic_domain(1, 3),
            q.evaluate_on_three_adic_domain(2, 3),
        ];
        let result_pq = Polynomial::<BS>::multiply_values3(values_p.clone(), values_q.clone());
        let result_qp = Polynomial::<BS>::multiply_values3(values_q, values_p);
        assert_eq!(result_pq, result_qp);
    }

    #[test]
    fn test_multiply_values3_round_trip() {
        let p = Polynomial::<BS>::with_coefficients(vec![bs(1), bs(2), bs(3)]);
        let q = Polynomial::<BS>::with_coefficients(vec![bs(4), bs(5), bs(6)]);
        let lhs = vec![
            p.evaluate_on_three_adic_domain(0, 3),
            p.evaluate_on_three_adic_domain(1, 3),
            p.evaluate_on_three_adic_domain(2, 3),
        ];
        let rhs = vec![
            q.evaluate_on_three_adic_domain(0, 3),
            q.evaluate_on_three_adic_domain(1, 3),
            q.evaluate_on_three_adic_domain(2, 3),
        ];
        let product = p.clone().multiply(q.clone());
        let result = Polynomial::<BS>::encode3(Polynomial::multiply_values3(lhs, rhs));
        assert_eq!(result, product);
    }

    #[test]
    fn test_lagrange0_two_adic_1() {
        let n = 1;
        let l0 = Polynomial::<GL4>::lagrange0_2(n);
        assert_eq!(l0.evaluate(gl4(1)), gl4(1));
    }

    #[test]
    fn test_lagrange0_two_adic_2() {
        let n = 2;
        let omega: GL4 = Polynomial::<GL4>::domain_element2(1, n).into();
        let l0 = Polynomial::<GL4>::lagrange0_2(n);
        assert_eq!(l0.evaluate(gl4(1)), gl4(1));
        assert_eq!(l0.evaluate(omega), gl4(0));
    }

    #[test]
    fn test_lagrange0_two_adic_4() {
        let n = 4;
        let omega: GL4 = Polynomial::<GL4>::domain_element2(1, n).into();
        let l0 = Polynomial::<GL4>::lagrange0_2(n);
        assert_eq!(l0.evaluate(gl4(1)), gl4(1));
        assert_eq!(l0.evaluate(omega), gl4(0));
        assert_eq!(l0.evaluate(omega.square()), gl4(0));
        assert_eq!(l0.evaluate(omega.cube()), gl4(0));
    }

    #[test]
    fn test_lagrange0_two_adic_8() {
        let n = 8;
        let omega: GL4 = Polynomial::<GL4>::domain_element2(1, n).into();
        let l0 = Polynomial::<GL4>::lagrange0_2(n);
        assert_eq!(l0.evaluate(gl4(1)), gl4(1));
        assert_eq!(l0.evaluate(omega), gl4(0));
        assert_eq!(l0.evaluate(omega.pow_small(2)), gl4(0));
        assert_eq!(l0.evaluate(omega.pow_small(3)), gl4(0));
        assert_eq!(l0.evaluate(omega.pow_small(4)), gl4(0));
        assert_eq!(l0.evaluate(omega.pow_small(5)), gl4(0));
        assert_eq!(l0.evaluate(omega.pow_small(6)), gl4(0));
        assert_eq!(l0.evaluate(omega.pow_small(7)), gl4(0));
    }

    #[test]
    fn test_lagrange0_three_adic_1() {
        let n = 1;
        let l0 = Polynomial::<BS>::lagrange0_3(n);
        assert_eq!(l0.evaluate(bs(1)), bs(1));
    }

    #[test]
    fn test_lagrange0_three_adic_3() {
        let n = 3;
        let omega = Polynomial::<BS>::domain_element3(1, n);
        let l0 = Polynomial::<BS>::lagrange0_3(n);
        assert_eq!(l0.evaluate(bs(1)), bs(1));
        assert_eq!(l0.evaluate(omega), bs(0));
        assert_eq!(l0.evaluate(omega.square()), bs(0));
    }

    #[test]
    fn test_lagrange0_three_adic_9() {
        let n = 9;
        let omega = Polynomial::<BS>::domain_element3(1, n);
        let l0 = Polynomial::<BS>::lagrange0_3(n);
        assert_eq!(l0.evaluate(bs(1)), bs(1));
        assert_eq!(l0.evaluate(omega), bs(0));
        assert_eq!(l0.evaluate(omega.pow_small(2)), bs(0));
        assert_eq!(l0.evaluate(omega.pow_small(3)), bs(0));
        assert_eq!(l0.evaluate(omega.pow_small(4)), bs(0));
        assert_eq!(l0.evaluate(omega.pow_small(5)), bs(0));
        assert_eq!(l0.evaluate(omega.pow_small(6)), bs(0));
        assert_eq!(l0.evaluate(omega.pow_small(7)), bs(0));
        assert_eq!(l0.evaluate(omega.pow_small(8)), bs(0));
    }
}
