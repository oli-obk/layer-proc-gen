//! Various position related data structures for 2d integer position handling.

use core::{
    cmp::Ordering,
    fmt::{self, Display},
    hash::{Hash, Hasher},
    iter,
    num::NonZeroU16,
    ops::{self, Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Range, Sub, SubAssign},
};
use derive_more::derive::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign};
use rand::{
    distr::{
        StandardUniform,
        uniform::{SampleRange, SampleUniform},
    },
    prelude::*,
};

/// A 2d point where you can choose the type and thus precision of the x and y indices.
/// By default uses [i64] which is the world coordinate type.
#[derive(
    Copy,
    Clone,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    AddAssign,
    Add,
    Mul,
    MulAssign,
    Sub,
    SubAssign,
    Div,
    DivAssign,
    Default,
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[mul(forward)]
#[div(forward)]
#[mul_assign(forward)]
#[div_assign(forward)]
pub struct Point2d<T = i64> {
    /// `x` position
    pub x: T,
    /// `y` position
    pub y: T,
}

// wtf is this needed instead of the derive which expands to the same code??
impl<T: Hash> Hash for Point2d<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.x.hash(state);
        self.y.hash(state);
    }
}

/// A line segment with a direction.
#[derive(PartialEq, Debug, Copy, Clone)]
pub struct Line<T = i64> {
    /// The start of the line segment.
    pub start: Point2d<T>,
    /// The end of the line segment.
    pub end: Point2d<T>,
}

macro_rules! test_intersection {
    ($ident:ident: $x:expr, $y:expr => $x2:expr, $y2:expr; $x_:expr, $y_:expr => $x2_:expr, $y2_:expr; $($r1:expr, $r2:expr)?) => {
        #[test]
        fn $ident() {
            let a = Line {
                start: Point2d::new($x, $y),
                end: Point2d::new($x2, $y2),
            };
            let b = Line {
                start: Point2d::new($x_, $y_),
                end: Point2d::new($x2_, $y2_),
            };
            #[allow(unused_assignments, unused_mut)]
            let mut res = Intersection::None;
            $(res = Intersection::Some(Point2d::new($r1, $r2));)?
            assert_eq!(b.get_intersection(a), res, "{a:?} doesn't intersect {b:?}");
        }
    };
}

macro_rules! test_intersection_parallel {
    ($ident:ident: $x:expr, $y:expr => $x2:expr, $y2:expr; $x_:expr, $y_:expr => $x2_:expr, $y2_:expr;) => {
        #[test]
        fn $ident() {
            let a = Line {
                start: Point2d::new($x, $y),
                end: Point2d::new($x2, $y2),
            };
            let b = Line {
                start: Point2d::new($x_, $y_),
                end: Point2d::new($x2_, $y2_),
            };
            assert_eq!(
                b.get_intersection(a),
                Intersection::Parallel,
                "{a:?} isn't parallel to {b:?}"
            );
        }
    };
}

test_intersection!(cross:
    40, 40 => 50, 50;
    40, 50 => 50, 40;
    45, 45
);

test_intersection!(same_start:
    40, 40 => 50, 40;
    40, 40 => 30, 35;
    40, 40
);

test_intersection!(same_end:
    33, 30 => 40, 40;
    20, 50 => 40, 40;
    40, 40
);

test_intersection!(intersect_start:
    10, 10 => 20, 20;
    15, 15 => 15, 0;
    15, 15
);

test_intersection!(intersect_start_up:
    10, 10 => 20, 20;
    15, 15 => 15, 20;
    // 15, 15 FIXME: would be nice if this point were detected
);

test_intersection!(intersect_end:
    10, 10 => 20, 20;
    15, 0 => 15, 15;
    // 15, 15 FIXME: would be nice if this point were detected
);

test_intersection!(intersect_end_up:
    10, 10 => 20, 20;
    15, 20 => 15, 15;
    15, 15
);

test_intersection_parallel!(same_start_same_infinite_line:
    40, 40 => 50, 50;
    40, 40 => 30, 30;
);

test_intersection_parallel!(same_end_same_infinite_line:
    30, 30 => 40, 40;
    50, 50 => 40, 40;
);

test_intersection_parallel!(same:
    30, 30 => 40, 40;
    30, 30 => 40, 40;
);

/// Different results that a line intersection check can have
#[derive(Debug, PartialEq)]
pub enum Intersection<T> {
    /// May also be on the same line, but as that would produce many
    /// intersections, not counted as an intersection.
    Parallel,
    /// No intersection
    None,
    /// Intersecting in a single point
    Some(Point2d<T>),
}

impl<
    T: Num
        + Display
        + Abs
        + Mul<Output = T>
        + MulAssign<T>
        + DivAssign<T>
        + Div<Output = T>
        + Add<Output = T>,
> Line<T>
{
    /// Returns a point where two line segments intersect (if any).
    ///
    /// Limitations (may be lifted in the future):
    /// * If a line segment starts or ends right on another line, only some constellations return an intersection.
    /// * If two line segments are on the same infinite line, there are potentially many points where they are the same. This functions bails out in that case.
    // impl from https://stackoverflow.com/a/14795484
    pub fn get_intersection(self, other: Self) -> Intersection<T> {
        let s10 = self.end - self.start;
        let s32 = other.end - other.start;

        let denom = s10.x * s32.y - s32.x * s10.y;
        if denom == T::ZERO {
            return Intersection::Parallel; // Collinear
        }
        let denom_positive = denom > T::ZERO;

        let s02 = self.start - other.start;
        let s_numer = s10.x * s02.y - s10.y * s02.x;
        if (s_numer < T::ZERO) == denom_positive {
            return Intersection::None; // No collision
        }
        let t_numer = s32.x * s02.y - s32.y * s02.x;
        if (t_numer < T::ZERO) == denom_positive {
            return Intersection::None; // No collision
        }
        if (s_numer > denom) == denom_positive || (t_numer > denom) == denom_positive {
            return Intersection::None; // No collision
        }
        // Collision detected
        Intersection::Some(self.start + s10 * t_numer / denom)
    }

    /// Shorten the line to make its manhattan length the given one.
    pub fn with_manhattan_length(self, len: T) -> Self {
        assert!(len > T::ZERO);
        let dir = self.end - self.start;
        let old_len = dir.x.abs() + dir.y.abs();
        let new_dir = dir * len / old_len;
        Self {
            start: self.start,
            end: self.start + new_dir,
        }
    }

    /// Compute the square of the length.
    pub fn len_squared(&self) -> T {
        (self.end - self.start).len_squared()
    }
}

impl<T> Line<T> {
    /// Swap the end and the start.
    pub fn flip(self) -> Self {
        Self {
            start: self.end,
            end: self.start,
        }
    }
}

macro_rules! test_pixels {
    ($ident:ident: $x:expr, $y:expr => $x2:expr, $y2:expr; $($a:expr, $b:expr;)*) => {
        #[test]
        fn $ident() {
            let mut pixels = alloc::vec![];

            Line {
                start: Point2d::new($x, $y),
                end: Point2d::new($x2, $y2),
            }
            .iter_all_touched_pixels(|p| pixels.push(p));
            assert_eq!(
                pixels,
                [
                    $(Point2d::new($a, $b),)*
                ]
            );
        }
    };
}

test_pixels! {
    all_pixels_horizontal: 10, 5 => 15, 5;
    10, 5;
    11, 5;
    12, 5;
    13, 5;
    14, 5;
    15, 5;
}

test_pixels! {
    all_pixels_vertical: 10, 5 => 10, 8;
    10, 5;
    10, 6;
    10, 7;
    10, 8;
}

test_pixels! {
    all_pixels_diagonal: 10, 5 => 12, 7;
    10, 5;
    11, 5;
    10, 6;
    11, 6;
    12, 6;
    11, 7;
    12, 7;
}

impl<T: Num> Line<T> {
    /// Create bounds where this line is the diagonal of.
    pub fn bounds(self) -> Bounds<T> {
        Bounds {
            min: self.start,
            max: self.end,
        }
        .normalize()
    }

    /// Iterate over all pixes that are touched by this line.
    pub fn iter_all_touched_pixels(self, mut pnt: impl FnMut(Point2d<T>)) {
        // https://stackoverflow.com/questions/24679963/precise-subpixel-line-drawing-algorithm-rasterization-algorithm

        let mut a = self.start;
        let mut b = self.end - a;

        let mut k = Point2d::splat(T::ZERO);
        match b.x.cmp(&T::ZERO) {
            Ordering::Greater => k.x = T::ONE,
            Ordering::Equal => {}
            Ordering::Less => {
                k.x = -T::ONE;
                b.x = -b.x;
            }
        }
        match b.y.cmp(&T::ZERO) {
            Ordering::Greater => k.y = T::ONE,
            Ordering::Equal => {}
            Ordering::Less => {
                k.y = -T::ONE;
                b.y = -b.y;
            }
        }
        b += Point2d::splat(T::ONE);
        if b.x >= b.y {
            let mut c = b.x;
            for i in T::iter_range(T::ZERO..b.x) {
                pnt(a); // this is normal pixel the two below are subpixels 
                c -= b.y;
                if c <= T::ZERO {
                    if i != b.x - T::ONE {
                        pnt(a + Point2d::new(k.x, T::ZERO))
                    }
                    c += b.x;
                    a.y += k.y;
                    if i != b.x - T::ONE {
                        pnt(a);
                    }
                }
                a.x += k.x;
            }
        } else {
            let mut c = b.y;
            for i in T::iter_range(T::ZERO..b.y) {
                pnt(a); // this is normal pixel the two below are subpixels 
                c -= b.x;
                if c <= T::ZERO {
                    if i != b.y - T::ONE {
                        pnt(a + Point2d::new(T::ZERO, k.y));
                    }
                    c += b.y;
                    a.x += k.x;
                    if i != b.y - T::ONE {
                        pnt(a);
                    }
                }
                a.y += k.y;
            }
        }
    }

    /// Convert the start and end point with one operation
    pub fn map<U>(self, mut f: impl FnMut(Point2d<T>) -> Point2d<U>) -> Line<U> {
        Line {
            start: f(self.start),
            end: f(self.end),
        }
    }
}

impl<T: fmt::Debug> fmt::Debug for Point2d<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (&self.x, &self.y).fmt(f)
    }
}

impl<T> Distribution<Point2d<T>> for StandardUniform
where
    StandardUniform: Distribution<T>,
{
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Point2d<T> {
        Point2d {
            x: self.sample(rng),
            y: self.sample(rng),
        }
    }
}

impl<T: Copy> Point2d<T> {
    /// Set `x` and `y` to the same value
    pub const fn splat(arg: T) -> Self {
        Self::new(arg, arg)
    }

    /// Basic constructor for when struct constructors are too inconvenient
    pub const fn new(x: T, y: T) -> Self {
        Self { x, y }
    }

    /// Apply a closure to both `x` and `y`
    pub fn map<U>(&self, f: impl Fn(T) -> U) -> Point2d<U> {
        Point2d {
            x: f(self.x),
            y: f(self.y),
        }
    }

    /// Connect a line segment from this point to the argument.
    pub fn to(self, other: Self) -> Line<T> {
        Line {
            start: self,
            end: other,
        }
    }

    /// Exchange `x` and `y`
    pub fn flip(self) -> Point2d<T> {
        Point2d {
            x: self.y,
            y: self.x,
        }
    }
}

impl<T: Neg<Output = T>> Point2d<T> {
    /// Return the perpendicular (right facing) vector of the same length.
    pub fn perp(self) -> Self {
        Self {
            x: -self.y,
            y: self.x,
        }
    }
}

/// Helper trait for computing absolute values of generic types.
pub trait Abs {
    /// Compute the absolute value of this type.
    /// No-op if the value is alread positive.
    fn abs(self) -> Self;
}

impl Abs for i64 {
    fn abs(self) -> Self {
        i64::abs(self)
    }
}

impl<T: Copy + Sub<Output = T> + Mul<Output = T> + Add<Output = T> + Abs> Point2d<T> {
    /// The square of the distance between two points
    pub fn dist_squared(self, center: Point2d<T>) -> T {
        (self - center).len_squared()
    }

    /// The square of the distance between the origin (`0, 0`) and this point.
    pub fn len_squared(self) -> T {
        let Self { x, y } = self;
        x * x + y * y
    }

    /// The manhattan distance between two points.
    pub fn manhattan_dist(self, city: Point2d<T>) -> T {
        let diff = city - self;
        diff.manhattan_len()
    }

    /// The manhattan distance to the origin.
    pub fn manhattan_len(&self) -> T {
        self.x.abs() + self.y.abs()
    }
}

impl From<Point2d<NonZeroU16>> for Point2d {
    fn from(value: Point2d<NonZeroU16>) -> Self {
        Self {
            x: value.x.get().into(),
            y: value.y.get().into(),
        }
    }
}

impl Point2d<i64> {
    /// Subtract two points element wise.
    pub const fn sub(mut self, rhs: Point2d) -> Point2d {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self
    }

    /// Multiply two points element wise.
    pub const fn mul(mut self, rhs: Point2d) -> Point2d {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self
    }

    /// Get the bytes of this point in native byte order.
    pub fn to_ne_bytes(&self) -> [u8; 16] {
        let mut array = [0; 16];
        for (dest, src) in array
            .iter_mut()
            .zip(self.x.to_ne_bytes().into_iter().chain(self.y.to_ne_bytes()))
        {
            *dest = src;
        }
        array
    }
}

impl<T: DivAssign + Copy> Div<T> for Point2d<T> {
    type Output = Self;
    fn div(mut self, rhs: T) -> Self::Output {
        self /= rhs;
        self
    }
}

impl<T: DivAssign + Copy> DivAssign<T> for Point2d<T> {
    fn div_assign(&mut self, rhs: T) {
        self.x /= rhs;
        self.y /= rhs;
    }
}

impl<T: MulAssign + Copy> Mul<T> for Point2d<T> {
    type Output = Self;
    fn mul(mut self, rhs: T) -> Self::Output {
        self *= rhs;
        self
    }
}

impl<T: MulAssign + Copy> MulAssign<T> for Point2d<T> {
    fn mul_assign(&mut self, rhs: T) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
/// A rectangle that includes the minimum and maximum values
pub struct Bounds<T = i64> {
    /// The corner closest to the origin.
    pub min: Point2d<T>,
    /// The corner furthest away from the origin.
    pub max: Point2d<T>,
}

impl<T: fmt::Debug> fmt::Debug for Bounds<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}..={:?}", self.min, self.max)
    }
}

impl<T: Copy + PartialEq + PartialOrd + SampleUniform> Bounds<T> {
    /// Generate a point within the bounds.
    pub fn sample<R: Rng + ?Sized>(self, rng: &mut R) -> Point2d<T> {
        Point2d {
            x: (self.min.x..self.max.x).sample_single(rng).unwrap(),
            y: (self.min.y..self.max.y).sample_single(rng).unwrap(),
        }
    }
}

impl<T> Bounds<T> {
    /// Apply a closure to both `min` and `max`
    pub fn map<U>(self, f: impl Fn(Point2d<T>) -> Point2d<U>) -> Bounds<U> {
        Bounds {
            min: f(self.min),
            max: f(self.max),
        }
    }
}

impl<T: Copy + PartialEq + PartialOrd + Ord> Bounds<T> {
    /// The range covered on the y axis
    pub fn y_range(&self) -> Range<T> {
        self.debug_assert_invariants();
        self.min.y..self.max.y
    }

    /// The range covered on the x axis
    pub fn x_range(&self) -> Range<T> {
        self.debug_assert_invariants();
        self.min.x..self.max.x
    }

    /// Whether a given point is within the 2d rectangle defined by this [Bounds].
    pub fn contains(&self, p: Point2d<T>) -> bool {
        self.x_range().contains(&p.x) && self.y_range().contains(&p.y)
    }

    /// Check whether [Self::min] is closer to the origin than [Self::max] in both dimensions.
    fn debug_assert_invariants(&self) {
        debug_assert!(self.min.x < self.max.x);
        debug_assert!(self.min.y < self.max.y);
    }

    /// Reorganize corners to match the invariant that [Self::min] is closer to the origin than [Self::max]
    pub fn normalize(self) -> Bounds<T> {
        let min = Point2d::new(self.min.x.min(self.max.x), self.min.y.min(self.max.y));
        let max = Point2d::new(self.min.x.max(self.max.x), self.min.y.max(self.max.y));
        Bounds { min, max }
    }
}

impl<T: Copy> Bounds<T> {
    /// Bounds at a single point with zero width and height.
    pub fn point(point: Point2d<T>) -> Self {
        Self {
            min: point,
            max: point,
        }
    }
}

impl<T: PartialOrd + Num + Copy + AddAssign> Bounds<T> {
    /// Iterate over all integer points within these bounds.
    pub fn iter(self) -> impl Iterator<Item = Point2d<T>> {
        let mut current = self.min;
        iter::from_fn(move || {
            if current.y > self.max.y {
                None
            } else {
                let item = current;
                current.x += T::ONE;
                if current.x > self.max.x {
                    current.x = self.min.x;
                    current.y += T::ONE;
                }
                Some(item)
            }
        })
    }
}

impl<
    T: Copy
        + Num
        + Add<Output = T>
        + Sub<Output = T>
        + DivAssign<T>
        + Mul<Output = T>
        + Abs
        + Div<Output = T>,
> Bounds<T>
{
    /// The middle point of these bounds.
    pub fn center(&self) -> Point2d<T> {
        (self.max - self.min) / T::TWO + self.min
    }

    /// Left top corner
    pub fn left_top(&self) -> Point2d<T> {
        self.min
    }

    /// Left bottom corner
    pub fn left_bottom(&self) -> Point2d<T> {
        Point2d {
            x: self.min.x,
            y: self.max.y,
        }
    }

    /// Right bottom corner
    pub fn right_bottom(&self) -> Point2d<T> {
        self.max
    }

    /// Right top corner
    pub fn right_top(&self) -> Point2d<T> {
        Point2d {
            x: self.max.x,
            y: self.min.y,
        }
    }

    /// Check whether a line intersects with this [Bounds]
    pub fn intersects(&self, line: Line<T>) -> bool {
        let bb = line.bounds();
        if self.overlaps(bb).is_none() {
            return false;
        }
        let v = line.end - line.start;
        if v.x == T::ZERO {
            return self.y_range().contains(&line.start.y);
        }
        if v.y == T::ZERO {
            return self.x_range().contains(&line.start.x);
        }
        if v.x.abs() > v.y.abs() {
            // slope is closer to horizontal than to vertical
            let y1 = line.start.y + (self.min.x - line.start.x) * v.y / v.x;
            let y2 = line.start.y + (self.max.x - line.start.x) * v.y / v.x;
            let y = self.y_range();
            y.contains(&y1) || y.contains(&y2)
            // if the Bounds is wider than high, the line may enter at the top and
            // come out the bottom without hitting either the left or right side.
            // These two conditions cover both negative and positive slopes
            || (y1 < y.start && y2 > y.end) || (y1 > y.end && y2 < y.start)
        } else {
            // slope is closer to vertical than to horizontal
            let x1 = line.start.x + (self.min.y - line.start.y) * v.x / v.y;
            let x2 = line.start.x + (self.max.y - line.start.y) * v.x / v.y;
            let x = self.x_range();
            x.contains(&x1) || x.contains(&x2)
            // if the Bounds is higher than wide, the line may enter on the left and
            // come out the right side without hitting either the top or bottom side.
            // These two conditions cover both negative and positive slopes
            || (x1 < x.start && x2 > x.end) || (x1 > x.end && x2 < x.start)
        }
    }

    /// Check whether this [Bounds] has any part that overlaps with the the other [Bounds].
    fn overlaps(self, b: Bounds<T>) -> Option<Bounds<T>> {
        self.debug_assert_invariants();
        b.debug_assert_invariants();

        // If one rectangle is on left side of other
        if self.min.x > b.max.x || b.min.x > self.max.x {
            return None;
        }

        // If one rectangle is above other
        if self.min.y > b.max.y || b.min.y > self.max.y {
            return None;
        }

        let min = Point2d::new(self.min.x.max(b.min.x), self.min.y.max(b.min.y));
        let max = Point2d::new(self.max.x.min(b.max.x), self.max.y.min(b.max.y));

        Some(Bounds { min, max })
    }
}

macro_rules! test_intersects {
    ($ident:ident: $x:expr, $y:expr => $x2:expr, $y2:expr; $x_:expr, $y_:expr => $x2_:expr, $y2_:expr) => {
        #[test]
        fn $ident() {
            let a = Line {
                start: Point2d::new($x, $y),
                end: Point2d::new($x2, $y2),
            };
            let b = Bounds {
                min: Point2d::new($x_, $y_),
                max: Point2d::new($x2_, $y2_),
            };
            assert!(b.intersects(a), "{a:?} doesn't intersect {b:?}");
        }
    };
}

test_intersects!(through: 40, 40 => 50, 50; 42, 43 => 46, 45);
test_intersects!(inside: 42, 43 => 46, 45; 40, 40 => 50, 50);
test_intersects!(corner: -10, 10 => 10, -10; 0, 0 => 5, 5);
test_intersects!(corner2: -10, -10 => 10, 10; 0, -5 => 5, 0);

macro_rules! test_overlaps {
    ($ident:ident: $x:expr, $y:expr => $x2:expr, $y2:expr; $x_:expr, $y_:expr => $x2_:expr, $y2_:expr; $($r1:expr, $r2:expr => $r3:expr, $r4:expr;)?) => {
        #[test]
        fn $ident() {
            let a = Bounds {
                min: Point2d::new($x, $y),
                max: Point2d::new($x2, $y2),
            };
            let b = Bounds {
                min: Point2d::new($x_, $y_),
                max: Point2d::new($x2_, $y2_),
            };
            #[allow(unused_assignments, unused_mut)]
            let mut res = None;
            $(res = Some(Bounds {
                min: Point2d::new($r1, $r2),
                max: Point2d::new($r3, $r4),
            });)?
            assert_eq!(a.overlaps(b), res, "{a:?} doesn't overlap {b:?}");
        }
    };
}

test_overlaps!(within:
    40, 40 => 50, 50;
    42, 43 => 46, 45;
    42, 43 => 46, 45;
);
test_overlaps!(without:
    42, 43 => 46, 45;
    40, 40 => 50, 50;
    42, 43 => 46, 45;
);
test_overlaps!(test_case_1:
    0, 0 => 10, 10;
    5, 0 => 15, 5;
    5, 0 => 10, 5;
);
test_overlaps!(test_case_2:
    0, 1 => 1, 2;
    -2, -3 => 0, 0;
);

impl<T: Copy + Add<Output = T> + Sub<Output = T>> Bounds<T> {
    /// Add padding on all sides.
    pub fn pad(&self, padding: Point2d<T>) -> Self {
        Self {
            min: self.min - padding,
            max: self.max + padding,
        }
    }
}

#[cfg(test)]
#[test]
fn iter() {
    let grid = Bounds {
        min: Point2d::new(10, 42),
        max: Point2d::new(12, 43),
    };
    let mut iter = grid.iter();
    assert_eq!(iter.next(), Some(grid.min));
    assert_eq!(iter.next(), Some(Point2d::new(11, 42)));
    assert_eq!(iter.next(), Some(Point2d::new(12, 42)));
    assert_eq!(iter.next(), Some(Point2d::new(10, 43)));
    assert_eq!(iter.next(), Some(Point2d::new(11, 43)));
    assert_eq!(iter.next(), Some(Point2d::new(12, 43)));
    assert_eq!(iter.next(), None);
    assert_eq!(iter.next(), None);
}

#[cfg(test)]
#[test]
fn iter_point() {
    let grid = Bounds::point(Point2d::new(10, 42));
    let mut iter = grid.iter();
    assert_eq!(iter.next(), Some(grid.min));
    assert_eq!(iter.next(), None);
    assert_eq!(iter.next(), None);
}

impl<T: DivAssign + Copy> Div<Point2d<T>> for Bounds<T> {
    type Output = Self;
    fn div(mut self, rhs: Point2d<T>) -> Self::Output {
        self.min /= rhs;
        self.max /= rhs;
        self
    }
}

/// A helper trait for specifying generic numeric types.
pub trait Num:
    Sized
    + Copy
    + AddAssign
    + SubAssign
    + Ord
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Eq
    + Add<Output = Self>
{
    /// The neutral value for addition and subtraction.
    const ZERO: Self;
    /// The neutral value for multiplication and division.
    const ONE: Self;
    /// For when you can't use `+` in const contexts, but need a `2`
    const TWO: Self;
    /// Iterate over a range. Workaround to [std::ops::Range]'s [Iterator] impl
    /// not being implementable for custom types.
    fn iter_range(range: ops::Range<Self>) -> impl Iterator<Item = Self>;
    /// Convert the value to a [u64]. Used for seeding random number generators
    /// from coordinates.
    fn as_u64(self) -> u64;
}

impl Num for i64 {
    const ZERO: i64 = 0;
    const ONE: i64 = 1;
    const TWO: i64 = 2;

    fn iter_range(range: ops::Range<Self>) -> impl Iterator<Item = Self> {
        range
    }

    fn as_u64(self) -> u64 {
        self as u64
    }
}
