# TGM · Terse Game Math

A single-header C++23 math library for games and graphics. Copy
[`include/tgm/tgm.h`](include/tgm/tgm.h) into your include directory. It only needs the
standard library. The header includes its MIT license.

```cpp
#include <tgm/tgm.h>

auto main() -> int {
    constexpr tgm::Rectanglef arena{{0, 0}, {1280, 720}};
    constexpr tgm::Circlef player{{640, 360}, 16.f};
    static_assert(tgm::contains(arena, player));

    const tgm::Segment2f path{{600, 300}, {700, 300}};
    const auto target = tgm::closest_point(path, player.center);
    const auto next = tgm::move_towards(player.center, target, 5.f);
    return next == tgm::Vec2f{640, 355} ? 0 : 1;
}
```

With CMake 3.23 or newer, add the source directory to your project and link the interface
target. Consumers inherit the include path and the C++23 requirement.

```cmake
add_subdirectory(thirdparty/terse-game-math)
target_link_libraries(game PRIVATE tgm::tgm)
```

## Conventions

- `Vec<T, N>` and `Mat<T, R, C>` store their components inline. Vectors are columns.
  Compose transforms as `projection * view * model * point`. Matrix indexing uses
  `m[row, column]` and storage is column-major.
- The default matrix is zero. Use `Mat4f::identity()` to start with an identity matrix.
  Vector multiplication is componentwise. Matrix multiplication is the algebraic product.
- Angles are in radians. A positive quarter turn maps +X to +Y. In a Y-down window this
  looks clockwise. For 3D, `look_at` faces −Z in right-handed view space. Projected depth
  ranges from 0 to 1.
- Named components, subscripts and columns refer to their owner on lvalues. Temporaries
  return copies. Only lvalues provide `data()`. Pointers expire with the owner.
- Arithmetic and geometry use fixed-size values. Formatting via `std::format` or stream
  insertion may allocate.

## Geometry

The dimension in `Segment<T, N>`, `Line<T, N>`, `Ray<T, N>`, `Triangle<T, N>` and
`Aabb<T, N>` is the number of coordinates per point. For example, `Triangle3f` is a
triangle in 3D space. A circle and a sphere each have their own measurements.

| Type | Fields | Operations |
|---|---|---|
| `Segment2f`, `Segment3d` | `start`, `end` | `displacement`, `length`, `length_sq`, `at`, `midpoint` |
| `Ray2f`, `Line3d` | `origin`, `direction` | `at(t)` with non-negative t for rays |
| `Triangle2f`, `Triangle3d` | `a`, `b`, `c` | `centroid`, `perimeter`, 2D and 3D `area`, 2D `signed_area`, 3D `normal(tri)` |
| `Aabb2f`, `Aabb3i` | `lower`, `upper` | `center`, `size` |
| `Rectanglef`, `Rectanglei` | `top_left`, `size` | `left`, `right`, `top`, `bottom`, `center`, `area`, `perimeter` |
| `Circlef` | `center`, `radius` | `diameter`, `area`, `circumference` |
| `RegularPolygonf` | `center`, `radius`, `sides`, `rotation` | `vertex(i)`, `area`, `perimeter` |
| `Spheref` | `center`, `radius` | `diameter`, `surface_area`, `volume` |
| `Planef` | `point`, `normal` | `signed_distance(plane, point)` |

Use the suffix `f` for float or `d` for double. Rectangles and boxes also support
32-bit signed integer coordinates with the suffix `i`. Integer centers round towards
the lower corner. A regular polygon uses its circumradius and the angle of vertex zero
from +X. Indices start at zero.

Use `shape.cast<U>()` to convert a shape's coordinates and measurements with
`static_cast`. Boxes and rectangles accept integral and floating-point types. Other
shapes require a floating-point type. A regular polygon keeps its side count.

### Box operations

`expanded(box, padding)` moves every face outwards by the same non-negative amount.
`inset(box, padding)` moves the faces inwards. Opposite faces may meet but must
not cross. For a 2D box, `to_rectangle(box)` uses the lower corner and size.

```cpp
constexpr tgm::Aabb2f box{{10, 20}, {100, 60}};
constexpr auto inner = tgm::inset(box, 5.f);
constexpr auto rect = tgm::to_rectangle(inner);
static_assert(rect.size == tgm::Vec2f{80, 30});
static_assert(tgm::bounds(rect).lower == inner.lower);
static_assert(tgm::expanded(inner, 5.f).cast<double>().upper == tgm::Vec2d{100, 60});
```

### Queries

- `bounds(shape)` returns an axis-aligned box for a circle, sphere, rectangle, segment
  or triangle.
- `contains(shape, point)` works on circles, spheres, rectangles, boxes and 2D triangles.
  Rectangles can contain circles or other rectangles. Boxes can contain other boxes.
- `intersects(a, b)` accepts pairs of circles, spheres, rectangles, boxes or 2D segments,
  plus circle–rectangle, segment–box, ray–box and 2D segment–circle pairs in either order.
- `closest_point(shape, point)` works on lines, rays, segments, planes, rectangles and
  boxes. Points inside a rectangle or box stay in place.

Shapes include their boundaries. Tangency, shared endpoints and collinear overlap count
as intersections. A zero-length segment represents its endpoint. A collapsed 2D triangle
contains the segment between its extreme vertices. Winding affects the sign of the 2D
area and the direction of the 3D normal.

Predicates use zero tolerance by default. Several float queries widen their intermediate
calculations to double.

### Clipping

`clip(path, shape)` returns `std::optional<IntersectionInterval<T>>` for floating-point
inputs. The closed interval `[enter, exit]` gives the part of the path inside the shape.
A miss returns `std::nullopt`.

- `clip(segment, box)` and `clip(segment, circle)` return fractions in [0, 1].
  Circle clipping is a 2D operation and uses `std::sqrt` at runtime in C++23.
- `clip(ray, box)` returns non-negative parameters for the original direction.
  They are distances only when the direction has unit length.

```cpp
constexpr tgm::Segment2f path{{0, 2}, {8, 2}};
constexpr tgm::Aabb2f box{{2, 1}, {6, 3}};
constexpr auto hit = tgm::clip(path, box);
static_assert(hit && hit->enter == 0.25f && hit->exit == 0.75f);
static_assert(path.at(hit->enter) == tgm::Vec2f{2, 2});

constexpr tgm::Ray2f ray{{0, 2}, {2, 0}};
constexpr auto along_ray = tgm::clip(ray, box);
static_assert(along_ray && along_ray->enter == 1.f && along_ray->exit == 3.f);
static_assert(ray.at(along_ray->enter) == path.at(hit->enter));

const auto chord = tgm::clip(path, tgm::Circlef{{4, 2}, 2.f});
// chord->enter == 0.25f and chord->exit == 0.75f
```

A path starting inside has `enter == 0`. A segment ending inside has `exit == 1`.
Touching at just one point gives equal parameters. A zero-length segment inside or
on the boundary returns [0, 1], since every parameter gives the same point.
Float inputs use double for the interval comparisons. Use double inputs to keep
double precision in the returned parameters.

### Circle contacts

`contact_distance(a, b)` returns the sum of the radii. Use `contact(a, b, tolerance)`
to measure the pair once and reuse the result. The optional tolerance is a non-negative
distance in the same units as the radii.

```cpp
#include <limits>

#include <tgm/tgm.h>

auto main() -> int {
    constexpr tgm::Circlef a{{0, 0}, 2.f};
    constexpr tgm::Circlef b{{5.00001f, 0}, 3.f};
    constexpr tgm::Tolerancef policy{0.0001f, std::numeric_limits<float>::epsilon()};
    const auto pair = tgm::contact(a, b, policy.at(b.center.x()));
    return pair.gap > 0.f && pair.touching() ? 0 : 1;
}
```

`Tolerance<T>{absolute, relative}.at(scale)` returns the larger of `absolute` and
`relative * abs(scale)`. The caller chooses the scale. For example, a simulation can use
the largest absolute coordinate of either center. The aliases are `Tolerancef` and `Toleranced`.

`CircleContact<T>` (aliases `CircleContactf` and `CircleContactd`) stores the center
displacement `delta` from A to B, its length `distance`, the signed surface gap
`distance - contact_distance(a, b)` and the supplied `tolerance`. A negative gap means
overlap. Changing the tolerance leaves the measurements unchanged.

- `touching()` accepts overlap and gaps up to and including the tolerance.
- `at_gap(desired)` accepts either edge of the tolerance band around the desired gap.
- `below_gap(minimum)` reports a gap strictly below that band.
- `normal_or(fallback)` returns the unit direction from A to B, or the supplied vector
  when the centers coincide.

For a boolean query, `intersects(a, b, tolerance)` compares squared distance against
`(ra + rb + tolerance)²`. It adds the linear tolerance before squaring.
It widens float inputs to double before summing. The contact calculation keeps the
measurements in `T`, so rounding can give a different answer near tangency. When several
decisions must agree, use the same contact result for all of them.

## Motion and transforms

- `project` and `reject` split a vector along and perpendicular to an axis.
  `angle_between` returns the unsigned angle. `signed_angle` gives the 2D turn.
- `clamp_length` caps magnitude. `move_towards` limits displacement and stops at the
  target. `rotate_towards` limits the 2D turn and preserves the original speed.
- `wrap(x, low, high)` uses the half-open interval [low, high). `wrap_angle`,
  `delta_angle` and `lerp_angle` use [−π, π). A half-turn tie resolves to −π.
  `inverse_lerp` and `remap` support extrapolation. `smoothstep` and `smootherstep`
  clamp their input to the interpolation range.

```cpp
#include <tgm/tgm.h>

auto main() -> int {
    const auto model = tgm::translation(tgm::Vec2f{10, -5})
                       * tgm::rotation(tgm::radians(90.f))
                       * tgm::scale(tgm::Vec2f{2.f});
    const auto p = tgm::transform_point(model, tgm::Vec2f{1, 0});
    const auto v = tgm::transform_vector(model, tgm::Vec2f{1, 0});
    return tgm::approx_eq(p, tgm::Vec2f{10, -3}) && tgm::approx_eq(v, tgm::Vec2f{0, 2})
           ? 0 : 1;
}
```

Affine transformation of a point includes the translation. A direction uses homogeneous
w = 0. For a perspective projection, multiply a homogeneous point and divide by the
resulting w explicitly.

## Preconditions

Use finite inputs and representable intermediate results. Validate external data before
constructing shapes. Debug assertions check internal preconditions.

- Use non-negative radii, extents and motion limits. Order box corners componentwise.
  Provide at least three sides for a regular polygon.
- Use nonzero directions for lines and rays, nonzero normals for planes, and nonzero
  vectors for angles and projection axes. A triangle must have positive area to get
  a unit normal. Use `normalize_or` if a zero direction is possible.
- Use distinct source endpoints for `inverse_lerp`, `remap` and ranged `smoothstep`.
  Use strictly increasing endpoints for `wrap`.

## Migration from TLA

TGM 0.2.0 builds on [TLA 0.1.0](https://github.com/twist347/terse-linear-algebra/tree/51e0773665d68f0e3245b64daf06fd227d30f196).
Replace `<tla/tla.h>` with `<tgm/tgm.h>`, `tla::` with `tgm::`, and the CMake target
`tla::tla` with `tgm::tgm`. Keep a named vector or matrix alive when using its data pointer.

## Tests

Use a C++23 compiler supporting explicit object parameters, multidimensional subscripts
and a standard library with `std::format`. On Linux with Clang 22, run

```sh
cmake -S . -B build/debug -DCMAKE_CXX_COMPILER=clang++-22 -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug --parallel 4
ctest --test-dir build/debug --output-on-failure
```

`TGM_BUILD_TEST` defaults to ON for a standalone build and OFF when embedded.

TGM is distributed under the [MIT license](LICENSE).
