#pragma once

// Terse Game Math 0.2.0. Copyright (c) 2026 twist347.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <type_traits>

// ============================================================================
// concepts
// ============================================================================

namespace tgm::detail {
    template<typename T>
    concept Character = std::same_as<T, char> || std::same_as<T, wchar_t>
                        || std::same_as<T, char8_t> || std::same_as<T, char16_t>
                        || std::same_as<T, char32_t>;

    template<typename T>
    concept Plain = std::same_as<T, std::remove_cv_t<T> >;

    // Widen float inputs before differences, products and radius sums.
    template<typename T>
    using Wide = std::common_type_t<T, double>;

    // Lvalues lend their elements. A temporary returns an independent copy.
    template<typename Owner, typename Element>
    [[nodiscard]] constexpr auto element(Element &value) noexcept -> decltype(auto) {
        if constexpr (std::is_lvalue_reference_v<Owner>) {
            return (value);
        } else {
            return std::remove_cv_t<Element>{value};
        }
    }
}

namespace tgm {
    template<typename T>
    concept Integral = std::integral<T> && !std::same_as<T, bool>
                       && !detail::Character<T> && detail::Plain<T>;

    template<typename T>
    concept Floating = std::floating_point<T> && detail::Plain<T>;

    template<typename T>
    concept Number = Integral<T> || Floating<T>;
}

// ============================================================================
// scalars and angles
// ============================================================================

namespace tgm {
    template<Floating T>
    inline constexpr T pi = std::numbers::pi_v<T>;

    template<Floating T>
    inline constexpr T tau = T{2} * pi<T>;

    // The absolute term has the units of the measurement. The relative term is a ratio.
    template<Floating T>
    struct Tolerance {
        T absolute{};
        T relative{};

        [[nodiscard]] constexpr auto at(T scale) const noexcept -> T {
            assert(absolute >= T{} && relative >= T{});
            return std::max(absolute, relative * std::abs(scale));
        }
    };

    using Tolerancef = Tolerance<float>;
    using Toleranced = Tolerance<double>;

    template<Floating T>
    [[nodiscard]] constexpr auto saturate(T x) noexcept -> T {
        return std::clamp(x, T{0}, T{1});
    }

    // Both interpolation functions allow extrapolation and reversed ranges.
    template<Floating T>
    [[nodiscard]] constexpr auto inverse_lerp(T a, T b, T x) noexcept -> T {
        assert(a != b);
        return (x - a) / (b - a);
    }

    template<Floating T>
    [[nodiscard]] constexpr auto remap(T x, T from, T to, T low, T high) noexcept -> T {
        return std::lerp(low, high, inverse_lerp(from, to, x));
    }

    template<Floating T>
    [[nodiscard]] constexpr auto smoothstep(T t) noexcept -> T {
        t = saturate(t);
        return t * t * (T{3} - T{2} * t);
    }

    template<Floating T>
    [[nodiscard]] constexpr auto smoothstep(T a, T b, T x) noexcept -> T {
        return smoothstep(inverse_lerp(a, b, x));
    }

    template<Floating T>
    [[nodiscard]] constexpr auto smootherstep(T t) noexcept -> T {
        t = saturate(t);
        // Evaluate near zero to avoid cancellation and overshoot near one.
        const auto x = t > T{0.5} ? T{1} - t : t;
        const auto value = x * x * x * (x * (x * T{6} - T{15}) + T{10});
        return t > T{0.5} ? T{1} - value : value;
    }

    // Wrap into [low, high). Preserve values already in range, including small angles.
    template<Floating T>
    [[nodiscard]] auto wrap(T x, T low, T high) noexcept -> T {
        assert(low < high);
        if (x >= low && x < high) {
            return x;
        }
        const auto offset = std::fmod(x - low, high - low);
        const auto result = offset < T{} ? high + offset : low + offset;
        return result < high ? result : low;
    }

    template<Floating T>
    [[nodiscard]] auto wrap_angle(T angle) noexcept -> T {
        const auto a = std::fmod(angle, tau<T>);
        if (a < -pi<T>) {
            return a + tau<T>;
        }
        return a >= pi<T> ? a - tau<T> : a;
    }

    // Shortest signed turn in [-pi, pi). An exact half-turn goes towards -pi.
    template<Floating T>
    [[nodiscard]] auto delta_angle(T from, T to) noexcept -> T {
        return wrap_angle(to - from);
    }

    template<Floating T>
    [[nodiscard]] auto lerp_angle(T from, T to, T t) noexcept -> T {
        return wrap_angle(from + delta_angle(from, to) * t);
    }
}

// ============================================================================
// vec
// ============================================================================

namespace tgm {
    template<Number T, std::size_t N>
        requires (N > 0)
    class Vec {
        std::array<T, N> m_data{};

    public:
        constexpr Vec() noexcept = default;

        template<typename... Args>
            requires (sizeof...(Args) == N && (std::convertible_to<Args, T> && ...))
        constexpr Vec(Args... args) noexcept : m_data{static_cast<T>(args)...} {
        }

        // broadcast: Vec2f{3.f} → {3.f, 3.f}. disabled for N == 1 to avoid overlap with variadic.
        explicit constexpr Vec(T v) noexcept requires (N > 1) {
            m_data.fill(v);
        }

        // Each component follows the same conversion rules as static_cast<U>.
        template<Number U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Vec<U, N> {
            Vec<U, N> result;
            for (std::size_t i = 0; i < N; ++i) {
                result[i] = static_cast<U>(m_data[i]);
            }
            return result;
        }

        [[nodiscard]] constexpr auto x(this auto &&self) noexcept -> decltype(auto) {
            return detail::element<decltype(self)>(self.m_data[0]);
        }

        [[nodiscard]] constexpr auto y(this auto &&self) noexcept -> decltype(auto)
            requires (N > 1) {
            return detail::element<decltype(self)>(self.m_data[1]);
        }

        [[nodiscard]] constexpr auto z(this auto &&self) noexcept -> decltype(auto)
            requires (N > 2) {
            return detail::element<decltype(self)>(self.m_data[2]);
        }

        [[nodiscard]] constexpr auto w(this auto &&self) noexcept -> decltype(auto)
            requires (N > 3) {
            return detail::element<decltype(self)>(self.m_data[3]);
        }

        [[nodiscard]] constexpr auto operator[](this auto &&self, std::size_t i) noexcept
            -> decltype(auto) {
            return detail::element<decltype(self)>(self.m_data[i]);
        }

        template<std::size_t... Is>
            requires (sizeof...(Is) > 0 && ((Is < N) && ...))
        [[nodiscard]] constexpr auto swizzle() const noexcept -> Vec<T, sizeof...(Is)> {
            return Vec<T, sizeof...(Is)>{m_data[Is]...};
        }

        [[nodiscard]] constexpr auto xy() const noexcept -> Vec<T, 2> requires (N >= 2) {
            return swizzle<0, 1>();
        }

        [[nodiscard]] constexpr auto xyz() const noexcept -> Vec<T, 3> requires (N >= 3) {
            return swizzle<0, 1, 2>();
        }

        // Extend to homogeneous coordinates with w = 1 for a point or 0 for a direction.
        [[nodiscard]] constexpr auto xyz(T w) const noexcept -> Vec<T, 3> requires (N == 2) {
            return {m_data[0], m_data[1], w};
        }

        [[nodiscard]] constexpr auto xyzw(T w) const noexcept -> Vec<T, 4> requires (N == 3) {
            return {m_data[0], m_data[1], m_data[2], w};
        }

        constexpr auto operator+=(const Vec &v) noexcept -> Vec & {
            for (std::size_t i = 0; i < N; ++i) {
                m_data[i] += v.m_data[i];
            }
            return *this;
        }

        constexpr auto operator-=(const Vec &v) noexcept -> Vec & {
            for (std::size_t i = 0; i < N; ++i) {
                m_data[i] -= v.m_data[i];
            }
            return *this;
        }

        constexpr auto operator*=(const Vec &v) noexcept -> Vec & {
            for (std::size_t i = 0; i < N; ++i) {
                m_data[i] *= v.m_data[i];
            }
            return *this;
        }

        constexpr auto operator/=(const Vec &v) noexcept -> Vec & {
            for (std::size_t i = 0; i < N; ++i) {
                m_data[i] /= v.m_data[i];
            }
            return *this;
        }

        constexpr auto operator*=(T s) noexcept -> Vec & {
            for (std::size_t i = 0; i < N; ++i) {
                m_data[i] *= s;
            }
            return *this;
        }

        constexpr auto operator/=(T s) noexcept -> Vec & {
            for (std::size_t i = 0; i < N; ++i) {
                m_data[i] /= s;
            }
            return *this;
        }

        [[nodiscard]] friend constexpr auto operator+(Vec lhs, const Vec &rhs) noexcept -> Vec {
            lhs += rhs;
            return lhs;
        }

        [[nodiscard]] friend constexpr auto operator-(Vec lhs, const Vec &rhs) noexcept -> Vec {
            lhs -= rhs;
            return lhs;
        }

        [[nodiscard]] friend constexpr auto operator*(Vec lhs, const Vec &rhs) noexcept -> Vec {
            lhs *= rhs;
            return lhs;
        }

        [[nodiscard]] friend constexpr auto operator/(Vec lhs, const Vec &rhs) noexcept -> Vec {
            lhs /= rhs;
            return lhs;
        }

        [[nodiscard]] friend constexpr auto operator*(Vec lhs, T rhs) noexcept -> Vec {
            lhs *= rhs;
            return lhs;
        }

        [[nodiscard]] friend constexpr auto operator*(T lhs, Vec rhs) noexcept -> Vec {
            rhs *= lhs;
            return rhs;
        }

        [[nodiscard]] friend constexpr auto operator/(Vec lhs, T rhs) noexcept -> Vec {
            lhs /= rhs;
            return lhs;
        }

        [[nodiscard]] constexpr auto operator-() const noexcept -> Vec {
            Vec res;
            for (std::size_t i = 0; i < N; ++i) {
                res.m_data[i] = -m_data[i];
            }
            return res;
        }

        [[nodiscard]] constexpr auto operator==(const Vec &) const noexcept -> bool = default;

        // contiguity is a hard invariant: GPU upload relies on it
        [[nodiscard]] constexpr auto data(this auto &&self) noexcept -> auto *
            requires std::is_lvalue_reference_v<decltype(self)> {
            static_assert(sizeof(Vec) == sizeof(T) * N, "padded vector: storage is not contiguous");
            return self.m_data.data();
        }

        // for structure binding
        template<std::size_t I>
        [[nodiscard]] constexpr auto get(this auto &&self) noexcept -> decltype(auto) {
            static_assert(I < N);
            return detail::element<decltype(self)>(self.m_data[I]);
        }
    };

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto dot(const Vec<T, N> &a, const Vec<T, N> &b) noexcept -> T {
        T res{};
        for (std::size_t i = 0; i < N; ++i) {
            res += a[i] * b[i];
        }
        return res;
    }

    // Z component of the cross product in the XY plane.
    template<Number T>
    [[nodiscard]] constexpr auto cross(const Vec<T, 2> &a, const Vec<T, 2> &b) noexcept -> T {
        return a.x() * b.y() - a.y() * b.x();
    }

    template<Number T>
    [[nodiscard]] constexpr auto cross(
        const Vec<T, 3> &a,
        const Vec<T, 3> &b
    ) noexcept -> Vec<T, 3> {
        return {
            a.y() * b.z() - a.z() * b.y(),
            a.z() * b.x() - a.x() * b.z(),
            a.x() * b.y() - a.y() * b.x(),
        };
    }

    // Positive quarter turn, from +X towards +Y.
    template<Number T>
    [[nodiscard]] constexpr auto perp(const Vec<T, 2> &v) noexcept -> Vec<T, 2> {
        return {-v.y(), v.x()};
    }

    template<Floating T>
    [[nodiscard]] auto from_angle(T a) noexcept -> Vec<T, 2> {
        return {std::cos(a), std::sin(a)};
    }

    template<Floating T>
    [[nodiscard]] auto angle(const Vec<T, 2> &v) noexcept -> T {
        assert((v.x() != T{0} || v.y() != T{0}) && "angle of a zero vector");
        return std::atan2(v.y(), v.x());
    }

    template<Floating T>
    [[nodiscard]] auto rotate(const Vec<T, 2> &v, T a) noexcept -> Vec<T, 2> {
        const auto axis = from_angle(a);
        return axis * v.x() + perp(axis) * v.y();
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto length_sq(const Vec<T, N> &v) noexcept -> T {
        return dot(v, v);
    }

    // not constexpr: std::sqrt becomes constexpr only in C++26.
    template<Floating T, std::size_t N>
    [[nodiscard]] auto length(const Vec<T, N> &v) noexcept -> T {
        const auto squared = length_sq(v);
        if (std::isnormal(squared)) {
            return std::sqrt(squared);
        }
        // The norm may be representable even when its square overflows or underflows.
        T scale{};
        for (std::size_t i = 0; i < N; ++i) {
            scale = std::max(scale, std::abs(v[i]));
        }
        if (scale == T{} || !std::isfinite(scale)) {
            return std::sqrt(squared);
        }
        return scale * std::sqrt(length_sq(v / scale));
    }

    // Require a normal, nonzero length for division.
    template<Floating T, std::size_t N>
    [[nodiscard]] auto normalize(const Vec<T, N> &v) noexcept -> Vec<T, N> {
        const auto l = length(v);
        assert(l >= std::numeric_limits<T>::min() && "normalize of a zero-length vector");
        return v / l;
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] auto normalize_or(
        const Vec<T, N> &v,
        const Vec<T, N> &fallback
    ) noexcept -> Vec<T, N> {
        const auto l = length(v);
        return l >= std::numeric_limits<T>::min() ? v / l : fallback;
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto distance_sq(const Vec<T, N> &a, const Vec<T, N> &b) noexcept -> T {
        return length_sq(a - b);
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] auto distance(const Vec<T, N> &a, const Vec<T, N> &b) noexcept -> T {
        return length(a - b);
    }

    // GLSL convention: v is the incident vector, n is normalized
    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto reflect(
        const Vec<T, N> &v,
        const Vec<T, N> &n
    ) noexcept -> Vec<T, N> {
        return v - n * (T{2} * dot(v, n));
    }

    // Floating only: an integral t takes just 0 and 1
    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto lerp(
        const Vec<T, N> &a,
        const Vec<T, N> &b,
        T t
    ) noexcept -> Vec<T, N> {
        Vec<T, N> result;
        for (std::size_t i = 0; i < N; ++i) {
            result[i] = std::lerp(a[i], b[i], t);
        }
        return result;
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto min(const Vec<T, N> &a, const Vec<T, N> &b) noexcept -> Vec<T, N> {
        Vec<T, N> res;
        for (std::size_t i = 0; i < N; ++i) {
            res[i] = a[i] < b[i] ? a[i] : b[i];
        }
        return res;
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto max(const Vec<T, N> &a, const Vec<T, N> &b) noexcept -> Vec<T, N> {
        Vec<T, N> res;
        for (std::size_t i = 0; i < N; ++i) {
            res[i] = a[i] < b[i] ? b[i] : a[i];
        }
        return res;
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto abs(const Vec<T, N> &v) noexcept -> Vec<T, N> {
        Vec<T, N> res;
        for (std::size_t i = 0; i < N; ++i) {
            res[i] = v[i] < T{0} ? -v[i] : v[i];
        }
        return res;
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto clamp(
        const Vec<T, N> &v,
        const Vec<T, N> &lo, const Vec<T, N> &hi
    ) noexcept -> Vec<T, N> {
        return min(max(v, lo), hi);
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto clamp(const Vec<T, N> &v, T lo, T hi) noexcept -> Vec<T, N> {
        return clamp(v, Vec<T, N>{lo}, Vec<T, N>{hi});
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto saturate(const Vec<T, N> &v) noexcept -> Vec<T, N> {
        return clamp(v, T{0}, T{1});
    }

    // mixed tolerance: absolute near zero, relative at large magnitudes
    template<Floating T>
    [[nodiscard]] constexpr auto approx_eq(
        T a, T b,
        T eps = std::numeric_limits<T>::epsilon() * T{8}
    ) noexcept -> bool {
        const T d = a < b ? b - a : a - b;
        const T fa = a < T{0} ? -a : a;
        const T fb = b < T{0} ? -b : b;
        const T m = fa < fb ? fb : fa;
        return d <= eps * (m < T{1} ? T{1} : m);
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto approx_eq(
        const Vec<T, N> &a, const Vec<T, N> &b,
        T eps = std::numeric_limits<T>::epsilon() * T{8}
    ) noexcept -> bool {
        for (std::size_t i = 0; i < N; ++i) {
            if (!approx_eq(a[i], b[i], eps)) {
                return false;
            }
        }
        return true;
    }

    template<Floating T>
    [[nodiscard]] constexpr auto radians(T deg) noexcept -> T {
        return deg * (std::numbers::pi_v<T> / T{180});
    }

    template<Floating T>
    [[nodiscard]] constexpr auto degrees(T rad) noexcept -> T {
        return rad * (T{180} / std::numbers::pi_v<T>);
    }

    using Vec2i = Vec<std::int32_t, 2>;
    using Vec3i = Vec<std::int32_t, 3>;
    using Vec4i = Vec<std::int32_t, 4>;
    using Vec2f = Vec<float, 2>;
    using Vec3f = Vec<float, 3>;
    using Vec4f = Vec<float, 4>;
    using Vec2d = Vec<double, 2>;
    using Vec3d = Vec<double, 3>;
    using Vec4d = Vec<double, 4>;

    static_assert(sizeof(Vec2i) == sizeof(std::int32_t) * 2);
    static_assert(sizeof(Vec3i) == sizeof(std::int32_t) * 3);
    static_assert(sizeof(Vec4i) == sizeof(std::int32_t) * 4);
    static_assert(sizeof(Vec2f) == sizeof(float) * 2);
    static_assert(sizeof(Vec3f) == sizeof(float) * 3);
    static_assert(sizeof(Vec4f) == sizeof(float) * 4);
    static_assert(sizeof(Vec2d) == sizeof(double) * 2);
    static_assert(sizeof(Vec3d) == sizeof(double) * 3);
    static_assert(sizeof(Vec4d) == sizeof(double) * 4);
}

// ============================================================================
// projections, angles and bounded motion
// ============================================================================

namespace tgm::detail {
    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto projection_parameter(
        const Vec<T, N> &offset,
        const Vec<T, N> &direction
    ) noexcept -> Wide<T> {
        const auto axis = direction.template cast<Wide<T>>();
        const auto squared = length_sq(axis);
        assert(squared > 0);
        return dot(offset.template cast<Wide<T>>(), axis) / squared;
    }
}

namespace tgm {
    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto project(const Vec<T, N> &v, const Vec<T, N> &onto) noexcept
        -> Vec<T, N> {
        const auto t = detail::projection_parameter(v, onto);
        return (onto.template cast<detail::Wide<T>>() * t).template cast<T>();
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto reject(const Vec<T, N> &v, const Vec<T, N> &from) noexcept
        -> Vec<T, N> {
        return v - project(v, from);
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] auto angle_between(const Vec<T, N> &a, const Vec<T, N> &b) noexcept -> T {
        const auto u = normalize(a);
        const auto v = normalize(b);
        return T{2} * std::atan2(length(u - v), length(u + v));
    }

    template<Floating T>
    [[nodiscard]] auto signed_angle(const Vec<T, 2> &from, const Vec<T, 2> &to) noexcept -> T {
        const auto a = from.template cast<detail::Wide<T>>();
        const auto b = to.template cast<detail::Wide<T>>();
        assert(length_sq(a) > 0 && length_sq(b) > 0);
        return wrap_angle(static_cast<T>(std::atan2(cross(a, b), dot(a, b))));
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] auto clamp_length(const Vec<T, N> &v, T limit) noexcept -> Vec<T, N> {
        assert(limit >= T{});
        const T size = length(v);
        return size > limit ? v * (limit / size) : v;
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] auto move_towards(
        const Vec<T, N> &from,
        const Vec<T, N> &to,
        T max_distance
    ) noexcept -> Vec<T, N> {
        assert(max_distance >= T{});
        const auto delta = to - from;
        const T size = length(delta);
        return size <= max_distance ? to : from + delta * (max_distance / size);
    }

    // Turn towards a nonzero direction, preserving the length of the source vector.
    template<Floating T>
    [[nodiscard]] auto rotate_towards(
        const Vec<T, 2> &from,
        const Vec<T, 2> &to,
        T max_angle
    ) noexcept -> Vec<T, 2> {
        assert(max_angle >= T{});
        const T delta = signed_angle(from, to);
        return rotate(from, std::clamp(delta, -max_angle, max_angle));
    }
}

// ============================================================================
// mat
// ============================================================================

// conventions of this section, none of them changeable in isolation:
//   - column-major storage, column vectors, M * v
//   - right-handed view space, look_at faces -Z
//   - depth in [0, 1] (native to Vulkan and D3D; GL needs glClipControl, 4.5+)
//   - angles in radians

namespace tgm {
    template<Number T, std::size_t R, std::size_t C>
        requires (R > 0 && C > 0)
    class Mat {
        // column-major: m_cols[c] is column c
        std::array<Vec<T, R>, C> m_cols{};

    public:
        // zero, NOT identity: glm's mat4(1.0f) is a known trap
        constexpr Mat() noexcept = default;

        template<typename... Cols>
            requires (sizeof...(Cols) == C && (std::convertible_to<Cols, Vec<T, R> > && ...))
        constexpr Mat(Cols... cols) noexcept : m_cols{static_cast<Vec<T, R>>(cols)...} {
        }

        [[nodiscard]] static constexpr auto identity() noexcept -> Mat requires (R == C) {
            Mat res;
            for (std::size_t i = 0; i < R; ++i) {
                res.m_cols[i][i] = T{1};
            }
            return res;
        }

        [[nodiscard]] static constexpr auto diagonal(const Vec<T, R> &d) noexcept -> Mat
            requires (R == C) {
            Mat res;
            for (std::size_t i = 0; i < R; ++i) {
                res.m_cols[i][i] = d[i];
            }
            return res;
        }

        [[nodiscard]] constexpr auto col(this auto &&self, std::size_t c) noexcept
            -> decltype(auto) {
            return detail::element<decltype(self)>(self.m_cols[c]);
        }

        // by value: a row is not contiguous under column-major storage
        [[nodiscard]] constexpr auto row(std::size_t r) const noexcept -> Vec<T, C> {
            Vec<T, C> res;
            for (std::size_t c = 0; c < C; ++c) {
                res[c] = m_cols[c][r];
            }
            return res;
        }

        // math index order. no single-argument [] on purpose: that one
        // is what breeds the M[c][r] confusion
        [[nodiscard]] constexpr auto operator[](
            this auto &&self,
            std::size_t r,
            std::size_t c
        ) noexcept -> decltype(auto) {
            return detail::element<decltype(self)>(self.m_cols[c][r]);
        }

        // contiguity is a hard invariant: GPU upload relies on it
        [[nodiscard]] constexpr auto data(this auto &&self) noexcept -> auto *
            requires std::is_lvalue_reference_v<decltype(self)> {
            static_assert(sizeof(Mat) == sizeof(T) * R * C, "matrix columns must be contiguous");
            return self.m_cols[0].data();
        }

        // Vec::xyz() analogue: truncate to the top-left corner
        template<std::size_t R2, std::size_t C2>
            requires (R2 > 0 && C2 > 0 && R2 <= R && C2 <= C)
        [[nodiscard]] constexpr auto top_left() const noexcept -> Mat<T, R2, C2> {
            Mat<T, R2, C2> res;
            for (std::size_t c = 0; c < C2; ++c) {
                for (std::size_t r = 0; r < R2; ++r) {
                    res[r, c] = m_cols[c][r];
                }
            }
            return res;
        }

        constexpr auto operator+=(const Mat &m) noexcept -> Mat & {
            for (std::size_t c = 0; c < C; ++c) {
                m_cols[c] += m.m_cols[c];
            }
            return *this;
        }

        constexpr auto operator-=(const Mat &m) noexcept -> Mat & {
            for (std::size_t c = 0; c < C; ++c) {
                m_cols[c] -= m.m_cols[c];
            }
            return *this;
        }

        constexpr auto operator*=(T s) noexcept -> Mat & {
            for (std::size_t c = 0; c < C; ++c) {
                m_cols[c] *= s;
            }
            return *this;
        }

        constexpr auto operator/=(T s) noexcept -> Mat & {
            for (std::size_t c = 0; c < C; ++c) {
                m_cols[c] /= s;
            }
            return *this;
        }

        constexpr auto operator*=(const Mat &m) noexcept -> Mat & requires (R == C) {
            *this = *this * m;
            return *this;
        }

        [[nodiscard]] friend constexpr auto operator+(Mat lhs, const Mat &rhs) noexcept -> Mat {
            lhs += rhs;
            return lhs;
        }

        [[nodiscard]] friend constexpr auto operator-(Mat lhs, const Mat &rhs) noexcept -> Mat {
            lhs -= rhs;
            return lhs;
        }

        [[nodiscard]] friend constexpr auto operator*(Mat lhs, T rhs) noexcept -> Mat {
            lhs *= rhs;
            return lhs;
        }

        [[nodiscard]] friend constexpr auto operator*(T lhs, Mat rhs) noexcept -> Mat {
            rhs *= lhs;
            return rhs;
        }

        [[nodiscard]] friend constexpr auto operator/(Mat lhs, T rhs) noexcept -> Mat {
            lhs /= rhs;
            return lhs;
        }

        [[nodiscard]] constexpr auto operator-() const noexcept -> Mat {
            Mat res;
            for (std::size_t c = 0; c < C; ++c) {
                res.m_cols[c] = -m_cols[c];
            }
            return res;
        }

        [[nodiscard]] constexpr auto operator==(const Mat &) const noexcept -> bool = default;
    };
}

namespace tgm::detail {
    // inverse == adjugate / det. shared so that inverse and inverse_or
    // do not each roll their own copy
    template<Number T, std::size_t N>
        requires (N <= 4)
    [[nodiscard]] constexpr auto adjugate(const Mat<T, N, N> &m) noexcept -> Mat<T, N, N> {
        Mat<T, N, N> r;
        if constexpr (N == 1) {
            r[0, 0] = T{1};
        } else if constexpr (N == 2) {
            r[0, 0] = m[1, 1];
            r[0, 1] = -m[0, 1];
            r[1, 0] = -m[1, 0];
            r[1, 1] = m[0, 0];
        } else if constexpr (N == 3) {
            r[0, 0] = m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1];
            r[0, 1] = m[0, 2] * m[2, 1] - m[0, 1] * m[2, 2];
            r[0, 2] = m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1];
            r[1, 0] = m[1, 2] * m[2, 0] - m[1, 0] * m[2, 2];
            r[1, 1] = m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0];
            r[1, 2] = m[0, 2] * m[1, 0] - m[0, 0] * m[1, 2];
            r[2, 0] = m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0];
            r[2, 1] = m[0, 1] * m[2, 0] - m[0, 0] * m[2, 1];
            r[2, 2] = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0];
        } else {
            const T s0 = m[0, 0] * m[1, 1] - m[1, 0] * m[0, 1];
            const T s1 = m[0, 0] * m[1, 2] - m[1, 0] * m[0, 2];
            const T s2 = m[0, 0] * m[1, 3] - m[1, 0] * m[0, 3];
            const T s3 = m[0, 1] * m[1, 2] - m[1, 1] * m[0, 2];
            const T s4 = m[0, 1] * m[1, 3] - m[1, 1] * m[0, 3];
            const T s5 = m[0, 2] * m[1, 3] - m[1, 2] * m[0, 3];
            const T c5 = m[2, 2] * m[3, 3] - m[3, 2] * m[2, 3];
            const T c4 = m[2, 1] * m[3, 3] - m[3, 1] * m[2, 3];
            const T c3 = m[2, 1] * m[3, 2] - m[3, 1] * m[2, 2];
            const T c2 = m[2, 0] * m[3, 3] - m[3, 0] * m[2, 3];
            const T c1 = m[2, 0] * m[3, 2] - m[3, 0] * m[2, 2];
            const T c0 = m[2, 0] * m[3, 1] - m[3, 0] * m[2, 1];

            r[0, 0] = m[1, 1] * c5 - m[1, 2] * c4 + m[1, 3] * c3;
            r[0, 1] = -m[0, 1] * c5 + m[0, 2] * c4 - m[0, 3] * c3;
            r[0, 2] = m[3, 1] * s5 - m[3, 2] * s4 + m[3, 3] * s3;
            r[0, 3] = -m[2, 1] * s5 + m[2, 2] * s4 - m[2, 3] * s3;
            r[1, 0] = -m[1, 0] * c5 + m[1, 2] * c2 - m[1, 3] * c1;
            r[1, 1] = m[0, 0] * c5 - m[0, 2] * c2 + m[0, 3] * c1;
            r[1, 2] = -m[3, 0] * s5 + m[3, 2] * s2 - m[3, 3] * s1;
            r[1, 3] = m[2, 0] * s5 - m[2, 2] * s2 + m[2, 3] * s1;
            r[2, 0] = m[1, 0] * c4 - m[1, 1] * c2 + m[1, 3] * c0;
            r[2, 1] = -m[0, 0] * c4 + m[0, 1] * c2 - m[0, 3] * c0;
            r[2, 2] = m[3, 0] * s4 - m[3, 1] * s2 + m[3, 3] * s0;
            r[2, 3] = -m[2, 0] * s4 + m[2, 1] * s2 - m[2, 3] * s0;
            r[3, 0] = -m[1, 0] * c3 + m[1, 1] * c1 - m[1, 2] * c0;
            r[3, 1] = m[0, 0] * c3 - m[0, 1] * c1 + m[0, 2] * c0;
            r[3, 2] = -m[3, 0] * s3 + m[3, 1] * s1 - m[3, 2] * s0;
            r[3, 3] = m[2, 0] * s3 - m[2, 1] * s1 + m[2, 2] * s0;
        }
        return r;
    }
}

namespace tgm {
    // a linear combination of columns is the definition of M * v
    template<Number T, std::size_t R, std::size_t C>
    [[nodiscard]] constexpr auto operator*(
        const Mat<T, R, C> &m,
        const Vec<T, C> &v
    ) noexcept -> Vec<T, R> {
        Vec<T, R> res;
        for (std::size_t c = 0; c < C; ++c) {
            res += m.col(c) * v[c];
        }
        return res;
    }

    // each column of the result is one matvec.
    // NOTE: * on matrices is the matrix product, not componentwise as it is on Vec.
    template<Number T, std::size_t R, std::size_t K, std::size_t C>
    [[nodiscard]] constexpr auto operator*(
        const Mat<T, R, K> &a,
        const Mat<T, K, C> &b
    ) noexcept -> Mat<T, R, C> {
        Mat<T, R, C> res;
        for (std::size_t c = 0; c < C; ++c) {
            res.col(c) = a * b.col(c);
        }
        return res;
    }

    template<Number T, std::size_t R, std::size_t C>
    [[nodiscard]] constexpr auto transpose(const Mat<T, R, C> &m) noexcept -> Mat<T, C, R> {
        Mat<T, C, R> res;
        for (std::size_t c = 0; c < C; ++c) {
            for (std::size_t r = 0; r < R; ++r) {
                res[c, r] = m[r, c];
            }
        }
        return res;
    }

    // graphics never goes past 4, so explicit formulas rather than Gauss
    template<Number T, std::size_t N>
        requires (N <= 4)
    [[nodiscard]] constexpr auto determinant(const Mat<T, N, N> &m) noexcept -> T {
        if constexpr (N == 1) {
            return m[0, 0];
        } else if constexpr (N == 2) {
            return m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0];
        } else if constexpr (N == 3) {
            return m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
                   - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
                   + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]);
        } else {
            const T s0 = m[0, 0] * m[1, 1] - m[1, 0] * m[0, 1];
            const T s1 = m[0, 0] * m[1, 2] - m[1, 0] * m[0, 2];
            const T s2 = m[0, 0] * m[1, 3] - m[1, 0] * m[0, 3];
            const T s3 = m[0, 1] * m[1, 2] - m[1, 1] * m[0, 2];
            const T s4 = m[0, 1] * m[1, 3] - m[1, 1] * m[0, 3];
            const T s5 = m[0, 2] * m[1, 3] - m[1, 2] * m[0, 3];
            const T c5 = m[2, 2] * m[3, 3] - m[3, 2] * m[2, 3];
            const T c4 = m[2, 1] * m[3, 3] - m[3, 1] * m[2, 3];
            const T c3 = m[2, 1] * m[3, 2] - m[3, 1] * m[2, 2];
            const T c2 = m[2, 0] * m[3, 3] - m[3, 0] * m[2, 3];
            const T c1 = m[2, 0] * m[3, 2] - m[3, 0] * m[2, 2];
            const T c0 = m[2, 0] * m[3, 1] - m[3, 0] * m[2, 1];
            return s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
        }
    }

    // same pair as normalize/normalize_or: the degenerate case is caught by an assert
    template<Floating T, std::size_t N>
        requires (N <= 4)
    [[nodiscard]] constexpr auto inverse(const Mat<T, N, N> &m) noexcept -> Mat<T, N, N> {
        const T det = determinant(m);
        assert(det != T{0} && "inverse of a singular matrix");
        return detail::adjugate(m) * (T{1} / det);
    }

    template<Floating T, std::size_t N>
        requires (N <= 4)
    [[nodiscard]] constexpr auto inverse_or(
        const Mat<T, N, N> &m,
        const Mat<T, N, N> &fallback
    ) noexcept -> Mat<T, N, N> {
        const T det = determinant(m);
        return det != T{0} ? detail::adjugate(m) * (T{1} / det) : fallback;
    }

    // lighting under non-uniform scale needs this instead of the model matrix
    template<Floating T>
    [[nodiscard]] constexpr auto normal_matrix(const Mat<T, 4, 4> &m) noexcept -> Mat<T, 3, 3> {
        return transpose(inverse(m.template top_left<3, 3>()));
    }

    template<Floating T, std::size_t R, std::size_t C>
    [[nodiscard]] constexpr auto approx_eq(
        const Mat<T, R, C> &a, const Mat<T, R, C> &b,
        T eps = std::numeric_limits<T>::epsilon() * T{8}
    ) noexcept -> bool {
        for (std::size_t c = 0; c < C; ++c) {
            if (!approx_eq(a.col(c), b.col(c), eps)) {
                return false;
            }
        }
        return true;
    }

    // Affine transforms preserve homogeneous w. Only points include the translation.
    template<Number T>
    [[nodiscard]] constexpr auto transform_point(
        const Mat<T, 3, 3> &m,
        const Vec<T, 2> &p
    ) noexcept -> Vec<T, 2> {
        return (m * p.xyz(T{1})).xy();
    }

    template<Number T>
    [[nodiscard]] constexpr auto transform_vector(
        const Mat<T, 3, 3> &m,
        const Vec<T, 2> &v
    ) noexcept -> Vec<T, 2> {
        return (m * v.xyz(T{0})).xy();
    }

    template<Number T>
    [[nodiscard]] constexpr auto transform_point(
        const Mat<T, 4, 4> &m,
        const Vec<T, 3> &p
    ) noexcept -> Vec<T, 3> {
        return (m * p.xyzw(T{1})).xyz();
    }

    template<Number T>
    [[nodiscard]] constexpr auto transform_vector(
        const Mat<T, 4, 4> &m,
        const Vec<T, 3> &v
    ) noexcept -> Vec<T, 3> {
        return (m * v.xyzw(T{0})).xyz();
    }

    template<Number T>
    [[nodiscard]] constexpr auto translation(const Vec<T, 2> &t) noexcept -> Mat<T, 3, 3> {
        auto res = Mat<T, 3, 3>::identity();
        res.col(2) = t.xyz(T{1});
        return res;
    }

    template<Number T>
    [[nodiscard]] constexpr auto translation(const Vec<T, 3> &t) noexcept -> Mat<T, 4, 4> {
        auto res = Mat<T, 4, 4>::identity();
        res.col(3) = t.xyzw(T{1});
        return res;
    }

    // The vector dimension selects the transform, including for uniform scale.
    template<Number T>
    [[nodiscard]] constexpr auto scale(const Vec<T, 2> &s) noexcept -> Mat<T, 3, 3> {
        return Mat<T, 3, 3>::diagonal(s.xyz(T{1}));
    }

    template<Number T>
    [[nodiscard]] constexpr auto scale(const Vec<T, 3> &s) noexcept -> Mat<T, 4, 4> {
        return Mat<T, 4, 4>::diagonal(s.xyzw(T{1}));
    }

    template<Floating T>
    [[nodiscard]] auto rotation_x(T a) noexcept -> Mat<T, 4, 4> {
        const T c = std::cos(a);
        const T s = std::sin(a);
        return {
            Vec<T, 4>{T{1}, T{0}, T{0}, T{0}},
            Vec<T, 4>{T{0}, c, s, T{0}},
            Vec<T, 4>{T{0}, -s, c, T{0}},
            Vec<T, 4>{T{0}, T{0}, T{0}, T{1}},
        };
    }

    template<Floating T>
    [[nodiscard]] auto rotation_y(T a) noexcept -> Mat<T, 4, 4> {
        const T c = std::cos(a);
        const T s = std::sin(a);
        return {
            Vec<T, 4>{c, T{0}, -s, T{0}},
            Vec<T, 4>{T{0}, T{1}, T{0}, T{0}},
            Vec<T, 4>{s, T{0}, c, T{0}},
            Vec<T, 4>{T{0}, T{0}, T{0}, T{1}},
        };
    }

    template<Floating T>
    [[nodiscard]] auto rotation_z(T a) noexcept -> Mat<T, 4, 4> {
        const T c = std::cos(a);
        const T s = std::sin(a);
        return {
            Vec<T, 4>{c, s, T{0}, T{0}},
            Vec<T, 4>{-s, c, T{0}, T{0}},
            Vec<T, 4>{T{0}, T{0}, T{1}, T{0}},
            Vec<T, 4>{T{0}, T{0}, T{0}, T{1}},
        };
    }

    // A Z rotation leaves the third coordinate unchanged, including 2D homogeneous w.
    template<Floating T>
    [[nodiscard]] auto rotation(T a) noexcept -> Mat<T, 3, 3> {
        return rotation_z(a).template top_left<3, 3>();
    }

    // Rodrigues' formula.
    template<Floating T>
    [[nodiscard]] auto rotation(const Vec<T, 3> &axis, T a) noexcept -> Mat<T, 4, 4> {
        // the tolerance is generous on purpose: an axis that is wrong is wrong by
        // a lot, while a legitimately normalized one carries a few ulps of drift
        assert(approx_eq(length_sq(axis), T{1}, std::numeric_limits<T>::epsilon() * T{64})
            && "rotation about a non-normalized axis");

        const T c = std::cos(a);
        const T s = std::sin(a);
        const T k = T{1} - c;
        const T x = axis.x();
        const T y = axis.y();
        const T z = axis.z();
        return {
            Vec<T, 4>{c + x * x * k, y * x * k + z * s, z * x * k - y * s, T{0}},
            Vec<T, 4>{x * y * k - z * s, c + y * y * k, z * y * k + x * s, T{0}},
            Vec<T, 4>{x * z * k + y * s, y * z * k - x * s, c + z * z * k, T{0}},
            Vec<T, 4>{T{0}, T{0}, T{0}, T{1}},
        };
    }

    template<Floating T>
    [[nodiscard]] auto look_at(
        const Vec<T, 3> &eye,
        const Vec<T, 3> &center,
        const Vec<T, 3> &up
    ) noexcept -> Mat<T, 4, 4> {
        const auto f = normalize(center - eye);
        const auto s = normalize(cross(f, up));
        const auto u = cross(s, f);
        return {
            Vec<T, 4>{s.x(), u.x(), -f.x(), T{0}},
            Vec<T, 4>{s.y(), u.y(), -f.y(), T{0}},
            Vec<T, 4>{s.z(), u.z(), -f.z(), T{0}},
            Vec<T, 4>{-dot(s, eye), -dot(u, eye), dot(f, eye), T{1}},
        };
    }

    // fovy is the full vertical field of view in radians.
    template<Floating T>
    [[nodiscard]] auto perspective(T fovy, T aspect, T z_near, T z_far) noexcept -> Mat<T, 4, 4> {
        assert(fovy > T{0} && fovy < pi<T> && "perspective: fovy is outside (0, pi)");
        assert(aspect > T{0} && "perspective: aspect is not positive");
        assert(z_near > T{0} && "perspective: z_near is not positive");
        assert(z_far > z_near && "perspective: z_far is not beyond z_near");

        const T th = std::tan(fovy / T{2});
        Mat<T, 4, 4> res;
        res[0, 0] = T{1} / (aspect * th);
        res[1, 1] = T{1} / th;
        res[2, 2] = z_far / (z_near - z_far);
        res[2, 3] = -(z_far * z_near) / (z_far - z_near);
        res[3, 2] = T{-1};
        return res;
    }

    template<Floating T>
    [[nodiscard]] constexpr auto ortho(
        T l,
        T r,
        T b,
        T t,
        T z_near,
        T z_far
    ) noexcept -> Mat<T, 4, 4> {
        // only non-degeneracy is required. an inverted range is the usual way to
        // flip an axis -- ortho(0, w, h, 0, ...) is y-down screen space
        assert(r != l && t != b && z_far != z_near && "ortho: degenerate range");

        Mat<T, 4, 4> res;
        res[0, 0] = T{2} / (r - l);
        res[1, 1] = T{2} / (t - b);
        res[2, 2] = T{-1} / (z_far - z_near);
        res[0, 3] = -(r + l) / (r - l);
        res[1, 3] = -(t + b) / (t - b);
        res[2, 3] = -z_near / (z_far - z_near);
        res[3, 3] = T{1};
        return res;
    }

    // NDC -> screen. depth is already in [0, 1] and is left alone.
    template<Floating T>
    [[nodiscard]] constexpr auto viewport(T x, T y, T w, T h) noexcept -> Mat<T, 4, 4> {
        // a negative extent flips an axis on purpose; zero is always a bug
        assert(w != T{0} && h != T{0} && "viewport: zero extent");

        Mat<T, 4, 4> res;
        res[0, 0] = w / T{2};
        res[1, 1] = h / T{2};
        res[2, 2] = T{1};
        res[0, 3] = x + w / T{2};
        res[1, 3] = y + h / T{2};
        res[3, 3] = T{1};
        return res;
    }

    using Mat2f = Mat<float, 2, 2>;
    using Mat3f = Mat<float, 3, 3>;
    using Mat4f = Mat<float, 4, 4>;
    using Mat2d = Mat<double, 2, 2>;
    using Mat3d = Mat<double, 3, 3>;
    using Mat4d = Mat<double, 4, 4>;

    static_assert(sizeof(Mat2f) == sizeof(float) * 4);
    static_assert(sizeof(Mat3f) == sizeof(float) * 9);
    static_assert(sizeof(Mat4f) == sizeof(float) * 16);
    static_assert(sizeof(Mat2d) == sizeof(double) * 4);
    static_assert(sizeof(Mat3d) == sizeof(double) * 9);
    static_assert(sizeof(Mat4d) == sizeof(double) * 16);
}

// ============================================================================
// geometry shared across dimensions
// ============================================================================

namespace tgm {
    template<Floating T, std::size_t N>
    struct Segment {
        Vec<T, N> start{};
        Vec<T, N> end{};

        template<Floating U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Segment<U, N> {
            return {start.template cast<U>(), end.template cast<U>()};
        }

        [[nodiscard]] constexpr auto displacement() const noexcept -> Vec<T, N> {
            return end - start;
        }

        [[nodiscard]] constexpr auto length_sq() const noexcept -> T {
            return tgm::distance_sq(start, end);
        }

        [[nodiscard]] auto length() const noexcept -> T {
            return tgm::distance(start, end);
        }

        [[nodiscard]] constexpr auto at(T t) const noexcept -> Vec<T, N> {
            return lerp(start, end, t);
        }

        [[nodiscard]] constexpr auto midpoint() const noexcept -> Vec<T, N> {
            return at(T{0.5});
        }
    };

    // Both lines and rays use a nonzero direction of arbitrary length.
    template<Floating T, std::size_t N>
    struct Line {
        Vec<T, N> origin{};
        Vec<T, N> direction{};

        template<Floating U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Line<U, N> {
            return {origin.template cast<U>(), direction.template cast<U>()};
        }

        [[nodiscard]] constexpr auto at(T t) const noexcept -> Vec<T, N> {
            return origin + direction * t;
        }
    };

    template<Floating T, std::size_t N>
    struct Ray {
        Vec<T, N> origin{};
        Vec<T, N> direction{};

        template<Floating U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Ray<U, N> {
            return {origin.template cast<U>(), direction.template cast<U>()};
        }

        [[nodiscard]] constexpr auto at(T t) const noexcept -> Vec<T, N> {
            assert(t >= T{});
            return origin + direction * t;
        }
    };

    template<Floating T, std::size_t N>
        requires (N >= 2)
    struct Triangle {
        Vec<T, N> a{};
        Vec<T, N> b{};
        Vec<T, N> c{};

        template<Floating U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Triangle<U, N> {
            return {a.template cast<U>(), b.template cast<U>(), c.template cast<U>()};
        }

        [[nodiscard]] constexpr auto centroid() const noexcept -> Vec<T, N> {
            return (a + b + c) / T{3};
        }

        [[nodiscard]] auto perimeter() const noexcept -> T {
            return distance(a, b) + distance(b, c) + distance(c, a);
        }

        [[nodiscard]] constexpr auto signed_area() const noexcept -> T requires (N == 2) {
            return cross(b - a, c - a) / T{2};
        }

        [[nodiscard]] constexpr auto area() const noexcept -> T requires (N == 2) {
            const auto value = signed_area();
            return value < T{} ? -value : value;
        }

        [[nodiscard]] auto area() const noexcept -> T requires (N == 3) {
            return length(cross(b - a, c - a)) / T{2};
        }
    };

    // The winding determines the direction. Requires a non-degenerate triangle.
    template<Floating T>
    [[nodiscard]] auto normal(const Triangle<T, 3> &triangle) noexcept -> Vec<T, 3> {
        const auto ab = triangle.b - triangle.a;
        const auto ac = triangle.c - triangle.a;
        return normalize(cross(ab, ac));
    }

    // Closed, axis-aligned bounds. Each lower coordinate must be <= its upper coordinate.
    template<Number T, std::size_t N>
    struct Aabb {
        Vec<T, N> lower{};
        Vec<T, N> upper{};

        template<Number U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Aabb<U, N> {
            return {lower.template cast<U>(), upper.template cast<U>()};
        }

        [[nodiscard]] constexpr auto size() const noexcept -> Vec<T, N> {
            return upper - lower;
        }

        [[nodiscard]] constexpr auto center() const noexcept -> Vec<T, N> {
            Vec<T, N> result;
            for (std::size_t i = 0; i < N; ++i) {
                result[i] = std::midpoint(lower[i], upper[i]);
            }
            return result;
        }
    };

    using Segment2f = Segment<float, 2>;
    using Segment3f = Segment<float, 3>;
    using Segment2d = Segment<double, 2>;
    using Segment3d = Segment<double, 3>;
    using Ray2f = Ray<float, 2>;
    using Ray3f = Ray<float, 3>;
    using Ray2d = Ray<double, 2>;
    using Ray3d = Ray<double, 3>;
    using Line2f = Line<float, 2>;
    using Line3f = Line<float, 3>;
    using Line2d = Line<double, 2>;
    using Line3d = Line<double, 3>;
    using Triangle2f = Triangle<float, 2>;
    using Triangle3f = Triangle<float, 3>;
    using Triangle2d = Triangle<double, 2>;
    using Triangle3d = Triangle<double, 3>;
    using Aabb2f = Aabb<float, 2>;
    using Aabb3f = Aabb<float, 3>;
    using Aabb2d = Aabb<double, 2>;
    using Aabb3d = Aabb<double, 3>;
    using Aabb2i = Aabb<std::int32_t, 2>;
    using Aabb3i = Aabb<std::int32_t, 3>;
}

// ============================================================================
// planar shapes
// ============================================================================

namespace tgm {
    template<Floating T>
    struct Circle {
        Vec<T, 2> center{};
        T radius{};

        template<Floating U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Circle<U> {
            return {center.template cast<U>(), static_cast<U>(radius)};
        }

        [[nodiscard]] constexpr auto diameter() const noexcept -> T {
            return T{2} * radius;
        }

        [[nodiscard]] constexpr auto area() const noexcept -> T {
            return pi<T> * radius * radius;
        }

        [[nodiscard]] constexpr auto circumference() const noexcept -> T {
            return tau<T> * radius;
        }
    };

    // Screen coordinates with positive Y downwards and non-negative extents.
    template<Number T>
    struct Rectangle {
        Vec<T, 2> top_left{};
        Vec<T, 2> size{};

        template<Number U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Rectangle<U> {
            return {top_left.template cast<U>(), size.template cast<U>()};
        }

        [[nodiscard]] constexpr auto left() const noexcept -> T {
            return top_left.x();
        }

        [[nodiscard]] constexpr auto top() const noexcept -> T {
            return top_left.y();
        }

        [[nodiscard]] constexpr auto right() const noexcept -> T {
            return left() + size.x();
        }

        [[nodiscard]] constexpr auto bottom() const noexcept -> T {
            return top() + size.y();
        }

        [[nodiscard]] constexpr auto center() const noexcept -> Vec<T, 2> {
            return top_left + size / T{2};
        }

        [[nodiscard]] constexpr auto area() const noexcept -> T {
            return size.x() * size.y();
        }

        [[nodiscard]] constexpr auto perimeter() const noexcept -> T {
            return T{2} * (size.x() + size.y());
        }
    };

    // Circumradius and angle of vertex zero from +X, in radians.
    template<Floating T>
    struct RegularPolygon {
        Vec<T, 2> center{};
        T radius{};
        std::size_t sides{3};
        T rotation{};

        template<Floating U>
        [[nodiscard]] constexpr auto cast() const noexcept -> RegularPolygon<U> {
            return {
                center.template cast<U>(),
                static_cast<U>(radius),
                sides,
                static_cast<U>(rotation)
            };
        }

        [[nodiscard]] auto vertex(std::size_t index) const noexcept -> Vec<T, 2> {
            assert(sides >= 3 && index < sides && radius >= T{});
            const T step = tau<T> / static_cast<T>(sides);
            return center + from_angle(rotation + step * static_cast<T>(index)) * radius;
        }

        [[nodiscard]] auto area() const noexcept -> T {
            assert(sides >= 3 && radius >= T{});
            const auto n = static_cast<T>(sides);
            return n * radius * radius * std::sin(tau<T> / n) / T{2};
        }

        [[nodiscard]] auto perimeter() const noexcept -> T {
            assert(sides >= 3 && radius >= T{});
            const auto n = static_cast<T>(sides);
            return T{2} * n * radius * std::sin(pi<T> / n);
        }
    };

    using Circlef = Circle<float>;
    using Circled = Circle<double>;
    using Rectanglef = Rectangle<float>;
    using Rectangled = Rectangle<double>;
    using Rectanglei = Rectangle<std::int32_t>;
    using RegularPolygonf = RegularPolygon<float>;
    using RegularPolygond = RegularPolygon<double>;
}

// ============================================================================
// circle contacts
// ============================================================================

namespace tgm {
    // Delta points from the first center to the second. Negative gap means overlap.
    // Tolerance affects comparisons only, leaving the measured gap unchanged.
    template<Floating T>
    struct CircleContact {
        Vec<T, 2> delta{};
        T distance{};
        T gap{};
        T tolerance{};

        [[nodiscard]] constexpr auto touching() const noexcept -> bool {
            return gap <= tolerance;
        }

        [[nodiscard]] constexpr auto at_gap(T desired) const noexcept -> bool {
            return std::abs(gap - desired) <= tolerance;
        }

        [[nodiscard]] constexpr auto below_gap(T minimum) const noexcept -> bool {
            return gap < minimum && !at_gap(minimum);
        }

        [[nodiscard]] constexpr auto normal_or(Vec<T, 2> fallback) const noexcept -> Vec<T, 2> {
            return distance > T{} ? delta / distance : fallback;
        }
    };

    using CircleContactf = CircleContact<float>;
    using CircleContactd = CircleContact<double>;

    // Center distance at external tangency.
    template<Floating T>
    [[nodiscard]] constexpr auto contact_distance(
        const Circle<T> &a,
        const Circle<T> &b
    ) noexcept -> T {
        assert(a.radius >= T{} && b.radius >= T{});
        return a.radius + b.radius;
    }

    template<Floating T>
    [[nodiscard]] auto contact(
        const Circle<T> &a,
        const Circle<T> &b,
        T tolerance = T{}
    ) noexcept -> CircleContact<T> {
        assert(tolerance >= T{});
        const auto delta = b.center - a.center;
        const T distance = length(delta);
        return {delta, distance, distance - contact_distance(a, b), tolerance};
    }
}

// ============================================================================
// spatial shapes
// ============================================================================

namespace tgm {
    template<Floating T>
    struct Sphere {
        Vec<T, 3> center{};
        T radius{};

        template<Floating U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Sphere<U> {
            return {center.template cast<U>(), static_cast<U>(radius)};
        }

        [[nodiscard]] constexpr auto diameter() const noexcept -> T {
            return T{2} * radius;
        }

        [[nodiscard]] constexpr auto surface_area() const noexcept -> T {
            return T{4} * pi<T> * radius * radius;
        }

        [[nodiscard]] constexpr auto volume() const noexcept -> T {
            return surface_area() * radius / T{3};
        }
    };

    // The normal points to the positive half-space and need not be unit length.
    template<Floating T>
    struct Plane {
        Vec<T, 3> point{};
        Vec<T, 3> normal{T{}, T{}, T{1}};

        template<Floating U>
        [[nodiscard]] constexpr auto cast() const noexcept -> Plane<U> {
            return {point.template cast<U>(), normal.template cast<U>()};
        }
    };

    using Spheref = Sphere<float>;
    using Sphered = Sphere<double>;
    using Planef = Plane<float>;
    using Planed = Plane<double>;
}

// ============================================================================
// bounds and closest points
// ============================================================================

namespace tgm {
    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto expanded(const Aabb<T, N> &box, T padding) noexcept -> Aabb<T, N> {
        assert(padding >= T{});
        const Vec<T, N> offset{padding};
        return {box.lower - offset, box.upper + offset};
    }

    // Opposite faces may meet but must not cross.
    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto inset(const Aabb<T, N> &box, T padding) noexcept -> Aabb<T, N> {
        assert(padding >= T{});
        const Vec<T, N> offset{padding};
        for (std::size_t i = 0; i < N; ++i) {
            if constexpr (Integral<T>) {
                assert(padding <= std::midpoint(box.lower[i], box.upper[i]) - box.lower[i]);
            } else {
                assert(box.lower[i] + padding <= box.upper[i] - padding);
            }
        }
        return {box.lower + offset, box.upper - offset};
    }

    template<Number T>
    [[nodiscard]] constexpr auto to_rectangle(const Aabb<T, 2> &box) noexcept -> Rectangle<T> {
        assert(box.lower.x() <= box.upper.x() && box.lower.y() <= box.upper.y());
        return {box.lower, box.size()};
    }

    template<Number T>
    [[nodiscard]] constexpr auto bounds(const Rectangle<T> &rect) noexcept -> Aabb<T, 2> {
        assert(rect.size.x() >= T{} && rect.size.y() >= T{});
        return {rect.top_left, rect.top_left + rect.size};
    }

    template<Floating T>
    [[nodiscard]] constexpr auto bounds(const Circle<T> &circle) noexcept -> Aabb<T, 2> {
        assert(circle.radius >= T{});
        const Vec<T, 2> extent{circle.radius};
        return {circle.center - extent, circle.center + extent};
    }

    template<Floating T>
    [[nodiscard]] constexpr auto bounds(const Sphere<T> &sphere) noexcept -> Aabb<T, 3> {
        assert(sphere.radius >= T{});
        const Vec<T, 3> extent{sphere.radius};
        return {sphere.center - extent, sphere.center + extent};
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto bounds(const Segment<T, N> &segment) noexcept -> Aabb<T, N> {
        return {min(segment.start, segment.end), max(segment.start, segment.end)};
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto bounds(const Triangle<T, N> &tri) noexcept -> Aabb<T, N> {
        return {min(min(tri.a, tri.b), tri.c), max(max(tri.a, tri.b), tri.c)};
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto closest_point(
        const Aabb<T, N> &box,
        const Vec<T, N> &point
    ) noexcept -> Vec<T, N> {
        return clamp(point, box.lower, box.upper);
    }

    template<Number T>
    [[nodiscard]] constexpr auto closest_point(
        const Rectangle<T> &rect,
        const Vec<T, 2> &point
    ) noexcept -> Vec<T, 2> {
        return closest_point(bounds(rect), point);
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto closest_point(
        const Line<T, N> &line,
        const Vec<T, N> &point
    ) noexcept -> Vec<T, N> {
        return line.origin + project(point - line.origin, line.direction);
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto closest_point(
        const Ray<T, N> &ray,
        const Vec<T, N> &point
    ) noexcept -> Vec<T, N> {
        const auto t = detail::projection_parameter(point - ray.origin, ray.direction);
        if (t <= 0) {
            return ray.origin;
        }
        return ray.origin + (ray.direction.template cast<detail::Wide<T>>() * t).template cast<T>();
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto closest_point(
        const Segment<T, N> &segment,
        const Vec<T, N> &point
    ) noexcept -> Vec<T, N> {
        if (segment.start == segment.end) {
            return segment.start;
        }
        const auto t = detail::projection_parameter(point - segment.start, segment.displacement());
        return segment.at(static_cast<T>(saturate(t)));
    }

    template<Floating T>
    [[nodiscard]] constexpr auto closest_point(
        const Plane<T> &plane,
        const Vec<T, 3> &point
    ) noexcept -> Vec<T, 3> {
        return point - project(point - plane.point, plane.normal);
    }

    template<Floating T>
    [[nodiscard]] auto signed_distance(
        const Plane<T> &plane,
        const Vec<T, 3> &point
    ) noexcept -> T {
        return dot(point - plane.point, normalize(plane.normal));
    }
}

// ============================================================================
// closed-set queries, including boundaries and tangency
// ============================================================================

namespace tgm::detail {
    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto within_radius(
        const Vec<T, N> &a,
        const Vec<T, N> &b,
        Wide<T> radius
    ) noexcept -> bool {
        assert(radius >= 0);
        return distance_sq(a.template cast<Wide<T>>(), b.template cast<Wide<T>>())
               <= radius * radius;
    }

    template<Floating T>
    [[nodiscard]] constexpr auto orientation(
        const Vec<T, 2> &a,
        const Vec<T, 2> &b,
        const Vec<T, 2> &p
    ) noexcept -> int {
        const auto origin = a.template cast<Wide<T>>();
        const auto ab = b.template cast<Wide<T>>() - origin;
        const auto ap = p.template cast<Wide<T>>() - origin;
        const auto sign = cross(ab, ap);
        return (sign > 0) - (sign < 0);
    }
}

namespace tgm {
    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto contains(
        const Aabb<T, N> &box,
        const Vec<T, N> &point
    ) noexcept -> bool {
        for (std::size_t i = 0; i < N; ++i) {
            if (point[i] < box.lower[i] || point[i] > box.upper[i]) {
                return false;
            }
        }
        return true;
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto contains(
        const Aabb<T, N> &outer,
        const Aabb<T, N> &inner
    ) noexcept -> bool {
        return contains(outer, inner.lower) && contains(outer, inner.upper);
    }

    template<Number T>
    [[nodiscard]] constexpr auto contains(
        const Rectangle<T> &rect,
        const Vec<T, 2> &point
    ) noexcept -> bool {
        return contains(bounds(rect), point);
    }

    template<Number T>
    [[nodiscard]] constexpr auto contains(
        const Rectangle<T> &outer,
        const Rectangle<T> &inner
    ) noexcept -> bool {
        return contains(bounds(outer), bounds(inner));
    }

    template<Floating T>
    [[nodiscard]] constexpr auto contains(const Rectangle<T> &rect, const Circle<T> &c) noexcept
        -> bool {
        assert(c.radius >= T{});
        const auto center = c.center.template cast<detail::Wide<T>>();
        return center.x() - c.radius >= rect.left() && center.x() + c.radius <= rect.right()
               && center.y() - c.radius >= rect.top() && center.y() + c.radius <= rect.bottom();
    }

    template<Floating T>
    [[nodiscard]] constexpr auto contains(const Circle<T> &c, const Vec<T, 2> &point) noexcept
        -> bool {
        return detail::within_radius(c.center, point, c.radius);
    }

    template<Floating T>
    [[nodiscard]] constexpr auto contains(const Sphere<T> &s, const Vec<T, 3> &point) noexcept
        -> bool {
        return detail::within_radius(s.center, point, s.radius);
    }

    template<Floating T>
    [[nodiscard]] constexpr auto contains(const Triangle<T, 2> &tri, const Vec<T, 2> &point)
        noexcept -> bool {
        // The bounds also limit collinear triangles to the segment between their extremes.
        if (!contains(bounds(tri), point)) {
            return false;
        }
        const int ab = detail::orientation(tri.a, tri.b, point);
        const int bc = detail::orientation(tri.b, tri.c, point);
        const int ca = detail::orientation(tri.c, tri.a, point);
        return (ab >= 0 && bc >= 0 && ca >= 0) || (ab <= 0 && bc <= 0 && ca <= 0);
    }

    // Closed interval of path parameters inside a shape.
    template<Floating T>
    struct IntersectionInterval {
        T enter{};
        T exit{1};
    };

    using IntersectionIntervalf = IntersectionInterval<float>;
    using IntersectionIntervald = IntersectionInterval<double>;

    // Intersect [0, 1] with the interval allowed by each axis-aligned slab.
    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto clip(
        const Segment<T, N> &segment,
        const Aabb<T, N> &box
    ) noexcept -> std::optional<IntersectionInterval<T>> {
        using W = detail::Wide<T>;
        W enter = 0;
        W exit = 1;
        for (std::size_t i = 0; i < N; ++i) {
            const W a = segment.start[i];
            const W b = segment.end[i];
            const W low = box.lower[i];
            const W high = box.upper[i];
            assert(low <= high);

            if (std::max(a, b) < low || std::min(a, b) > high) {
                return std::nullopt;
            }

            // Only endpoints outside the slab need clipping. Parallel axes never divide.
            if (a < low || a > high) {
                const W face = a < low ? low : high;
                enter = std::max(enter, (face - a) / (b - a));
            }
            if (b < low || b > high) {
                const W face = b < low ? low : high;
                exit = std::min(exit, (face - a) / (b - a));
            }
            if (enter > exit) {
                return std::nullopt;
            }
        }
        return IntersectionInterval<T>{static_cast<T>(enter), static_cast<T>(exit)};
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto intersects(
        const Segment<T, N> &segment,
        const Aabb<T, N> &box
    ) noexcept -> bool {
        return clip(segment, box).has_value();
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto intersects(
        const Aabb<T, N> &box,
        const Segment<T, N> &segment
    ) noexcept -> bool {
        return intersects(segment, box);
    }

    // The ray parameter starts at zero and scales with the supplied direction.
    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto clip(
        const Ray<T, N> &ray,
        const Aabb<T, N> &box
    ) noexcept -> std::optional<IntersectionInterval<T>> {
        assert((ray.direction != Vec<T, N>{}));
        using W = detail::Wide<T>;
        W enter = 0;
        W exit = std::numeric_limits<W>::infinity();
        for (std::size_t i = 0; i < N; ++i) {
            const W origin = ray.origin[i];
            const W direction = ray.direction[i];
            const W low = box.lower[i];
            const W high = box.upper[i];
            assert(low <= high);

            if (direction == 0) {
                if (origin < low || origin > high) {
                    return std::nullopt;
                }
                continue;
            }

            const W a = (low - origin) / direction;
            const W b = (high - origin) / direction;
            enter = std::max(enter, std::min(a, b));
            exit = std::min(exit, std::max(a, b));
            if (enter > exit) {
                return std::nullopt;
            }
        }
        return IntersectionInterval<T>{static_cast<T>(enter), static_cast<T>(exit)};
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto intersects(
        const Ray<T, N> &ray,
        const Aabb<T, N> &box
    ) noexcept -> bool {
        return clip(ray, box).has_value();
    }

    template<Floating T, std::size_t N>
    [[nodiscard]] constexpr auto intersects(
        const Aabb<T, N> &box,
        const Ray<T, N> &ray
    ) noexcept -> bool {
        return intersects(ray, box);
    }

    template<Floating T>
    [[nodiscard]] auto clip(
        const Segment<T, 2> &segment,
        const Circle<T> &circle
    ) noexcept -> std::optional<IntersectionInterval<T>> {
        assert(circle.radius >= T{});
        using W = detail::Wide<T>;
        const auto path = segment.template cast<W>();
        const auto center = circle.center.template cast<W>();
        auto delta = path.displacement();
        auto offset = center - path.start;
        auto end_offset = center - path.end;
        W radius = circle.radius;

        // The discriminant contains fourth powers. Double already covers the float range.
        if constexpr (!std::same_as<T, float>) {
            const W extent = std::max({
                std::abs(delta.x()), std::abs(delta.y()),
                std::abs(offset.x()), std::abs(offset.y()), radius
            });
            if (extent > 0) {
                const W scale = std::scalbn(W{1}, std::ilogb(extent));
                delta /= scale;
                offset /= scale;
                end_offset /= scale;
                radius /= scale;
            }
        }

        const W radius_sq = radius * radius;
        const W c = length_sq(offset) - radius_sq;
        const W end_c = length_sq(end_offset) - radius_sq;
        if (c <= 0 && end_c <= 0) {
            return IntersectionInterval<T>{};
        }

        // A closest endpoint on the boundary gives an exact single-point contact.
        const W b = dot(offset, delta);
        const W end_b = dot(end_offset, delta);
        if ((c > 0 && b <= 0) || (end_c > 0 && end_b >= 0)) {
            return std::nullopt;
        }
        if (c == 0 && b <= 0) {
            return IntersectionInterval<T>{0, 0};
        }
        if (end_c == 0 && end_b >= 0) {
            return IntersectionInterval<T>{1, 1};
        }

        // The perpendicular distance test avoids subtracting two large along-path terms.
        const W a = length_sq(delta);
        const W area = cross(offset, delta);
        const W discriminant = a * radius_sq - area * area;
        if (discriminant < 0) {
            return std::nullopt;
        }

        if (discriminant == 0) {
            const T t = static_cast<T>(saturate(b / a));
            return IntersectionInterval<T>{t, t};
        }

        // Solve a*t*t - 2*b*t + c = 0 using the root that avoids cancellation.
        const W root = std::sqrt(discriminant);
        const W enter = c <= 0 ? W{0} : c / (b + root);
        const W exit = end_c <= 0 ? W{1} : (b < 0 ? c / (b - root) : (b + root) / a);
        return IntersectionInterval<T>{
            static_cast<T>(saturate(enter)),
            static_cast<T>(saturate(exit))
        };
    }

    template<Floating T>
    [[nodiscard]] auto intersects(const Segment<T, 2> &segment, const Circle<T> &circle) noexcept
        -> bool {
        return clip(segment, circle).has_value();
    }

    template<Floating T>
    [[nodiscard]] auto intersects(const Circle<T> &circle, const Segment<T, 2> &segment) noexcept
        -> bool {
        return intersects(segment, circle);
    }

    template<Number T, std::size_t N>
    [[nodiscard]] constexpr auto intersects(const Aabb<T, N> &a, const Aabb<T, N> &b) noexcept
        -> bool {
        for (std::size_t i = 0; i < N; ++i) {
            if (a.upper[i] < b.lower[i] || b.upper[i] < a.lower[i]) {
                return false;
            }
        }
        return true;
    }

    template<Number T>
    [[nodiscard]] constexpr auto intersects(const Rectangle<T> &a, const Rectangle<T> &b) noexcept
        -> bool {
        return intersects(bounds(a), bounds(b));
    }

    template<Floating T>
    [[nodiscard]] constexpr auto intersects(
        const Circle<T> &a,
        const Circle<T> &b,
        T tolerance = T{}
    ) noexcept -> bool {
        assert(a.radius >= T{} && b.radius >= T{} && tolerance >= T{});
        // Widen before summing the radii so a small linear tolerance survives rounding.
        const auto limit = detail::Wide<T>{a.radius} + b.radius + tolerance;
        return detail::within_radius(a.center, b.center, limit);
    }

    template<Floating T>
    [[nodiscard]] constexpr auto intersects(
        const Sphere<T> &a,
        const Sphere<T> &b
    ) noexcept -> bool {
        assert(a.radius >= T{} && b.radius >= T{});
        return detail::within_radius(a.center, b.center, detail::Wide<T>{a.radius} + b.radius);
    }

    template<Floating T>
    [[nodiscard]] constexpr auto intersects(const Circle<T> &c, const Rectangle<T> &rect) noexcept
        -> bool {
        return contains(c, closest_point(rect, c.center));
    }

    template<Floating T>
    [[nodiscard]] constexpr auto intersects(const Rectangle<T> &rect, const Circle<T> &c) noexcept
        -> bool {
        return intersects(c, rect);
    }

    template<Floating T>
    [[nodiscard]] constexpr auto intersects(const Segment<T, 2> &a, const Segment<T, 2> &b) noexcept
        -> bool {
        // Overlapping bounds cover end points, collinear overlap and zero-length segments.
        if (!intersects(bounds(a), bounds(b))) {
            return false;
        }
        return detail::orientation(a.start, a.end, b.start)
                   * detail::orientation(a.start, a.end, b.end) <= 0
               && detail::orientation(b.start, b.end, a.start)
                   * detail::orientation(b.start, b.end, a.end) <= 0;
    }
}

// ============================================================================
// structured bindings
// ============================================================================

template<tgm::Number T, std::size_t N>
    requires (N > 0)
struct std::tuple_size<tgm::Vec<T, N> > : std::integral_constant<std::size_t, N> {
};

template<std::size_t I, tgm::Number T, std::size_t N>
    requires (N > 0)
struct std::tuple_element<I, tgm::Vec<T, N> > {
    using type = T;
};

// ============================================================================
// formatting
// ============================================================================

template<tgm::Number T, std::size_t N>
    requires (N > 0)
struct std::formatter<tgm::Vec<T, N>, char> : std::formatter<std::string, char> {
    auto format(const tgm::Vec<T, N> &v, auto &ctx) const {
        std::string s = "(";
        for (std::size_t i = 0; i < N; ++i) {
            if (i != 0) s += ", ";
            s += std::format("{}", v[i]);
        }
        s += ')';
        return std::formatter<std::string, char>::format(s, ctx);
    }
};

// by rows and width-aligned: a matrix is read the way it is written in a formula,
// and column-major is a storage detail there is no reason to see while debugging
template<tgm::Number T, std::size_t R, std::size_t C>
    requires (R > 0 && C > 0)
struct std::formatter<tgm::Mat<T, R, C>, char> : std::formatter<std::string, char> {
    auto format(const tgm::Mat<T, R, C> &m, auto &ctx) const {
        std::array<std::string, R * C> cell;
        std::size_t w = 0;
        for (std::size_t r = 0; r < R; ++r) {
            for (std::size_t c = 0; c < C; ++c) {
                auto &e = cell[r * C + c];
                e = std::format("{}", m[r, c]);
                w = w < e.size() ? e.size() : w;
            }
        }

        std::string s;
        for (std::size_t r = 0; r < R; ++r) {
            if (r != 0) {
                s += '\n';
            }
            s += '[';
            for (std::size_t c = 0; c < C; ++c) {
                const auto &e = cell[r * C + c];
                s += ' ';
                s.append(w - e.size(), ' ');
                s += e;
            }
            s += " ]";
        }
        return std::formatter<std::string, char>::format(s, ctx);
    }
};

namespace tgm {
    template<Number T, std::size_t N>
        requires (N > 0)
    auto operator<<(std::ostream &os, const Vec<T, N> &v) -> std::ostream & {
        return os << std::format("{}", v);
    }

    template<Number T, std::size_t R, std::size_t C>
        requires (R > 0 && C > 0)
    auto operator<<(std::ostream &os, const Mat<T, R, C> &m) -> std::ostream & {
        return os << std::format("{}", m);
    }
}
