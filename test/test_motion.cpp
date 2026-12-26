#include <concepts>
#include <utility>

#include <doctest.h>

#include <tgm/tgm.h>

namespace {
    using namespace tgm;

    template<typename T>
    concept HasData = requires { std::declval<T>().data(); };

    static_assert(HasData<Vec2f &> && HasData<const Mat3f &>);
    static_assert(!HasData<Vec2f &&> && !HasData<const Mat3f &&>);
    static_assert(!HasData<const Vec2f &&> && !HasData<Mat3f &&>);
    static_assert(std::same_as<decltype(Vec2f{}.x()), float>);
    static_assert(std::same_as<decltype(Vec2f{}[0]), float>);
    static_assert(std::same_as<decltype(Mat3f{}.col(1)), Vec3f>);
    static_assert(std::same_as<decltype(Mat3f{}[0, 0]), float>);
    static_assert(std::same_as<decltype(std::declval<Vec2f &>().x()), float &>);
    static_assert(std::same_as<decltype(std::declval<const Mat3f &>().col(1)), const Vec3f &>);
    static_assert(project(Vec2f{3, 4}, Vec2f{2, 0}) == Vec2f{3, 0});
    static_assert(reject(Vec2f{3, 4}, Vec2f{2, 0}) == Vec2f{0, 4});

    TEST_CASE("Projection and rejection split a vector along a non-unit direction") {
        const Vec3d v{1, 2, 3};
        const Vec3d axis{-2, 1, 4};
        const auto along = project(v, axis);
        const auto across = reject(v, axis);
        CHECK(approx_eq(along + across, v));
        CHECK(approx_eq(dot(across, axis), 0.));
        CHECK(approx_eq(cross(along, axis), Vec3d{}));
    }

    TEST_CASE("Angles distinguish signed planar turns and unsigned spatial angles") {
        constexpr Vec2f x{2, 0};
        constexpr Vec2f y{0, 4};
        CHECK(approx_eq(signed_angle(x, y), pi<float> / 2));
        CHECK(approx_eq(signed_angle(y, x), -pi<float> / 2));
        CHECK(signed_angle(x, -x) == -pi<float>);
        CHECK(approx_eq(angle_between(y, x), pi<float> / 2));
        CHECK(approx_eq(angle_between(Vec3d{0, 0, 5}, Vec3d{0, 0, -3}), pi<double>));
        CHECK(approx_eq(angle_between(Vec4f{1.f}, Vec4f{2.f}), 0.f));
    }

    TEST_CASE("Rotation towards a target bounds the turn and preserves speed") {
        const Vec2f start{5, 0};
        const Vec2f target{0, -1};
        CHECK(rotate_towards(start, target, 0.f) == start);
        CHECK(approx_eq(rotate_towards(start, target, pi<float>), Vec2f{0, -5}));
        const auto step = rotate_towards(start, target, 0.1f);
        CHECK(approx_eq(length(step), 5.f));
        CHECK(approx_eq(signed_angle(start, step), -0.1f));
    }

    TEST_CASE("Bounded movement reaches the target without overshooting or dividing by zero") {
        const Vec2f v{3, 4};
        CHECK(clamp_length(v, 6.f) == v);
        CHECK(clamp_length(v, 0.f) == Vec2f{});
        CHECK(clamp_length(Vec2f{}, 0.f) == Vec2f{});
        CHECK(clamp_length(v, 2.5f) == Vec2f{1.5f, 2.f});
        CHECK(move_towards(v, v, 0.f) == v);
        CHECK(move_towards(Vec2f{}, v, 6.f) == v);
        CHECK(move_towards(Vec2f{}, v, 2.5f) == Vec2f{1.5f, 2.f});
        CHECK(move_towards(Vec3d{1, 2, 5}, Vec3d{1, 2, 1}, 2.) == Vec3d{1, 2, 3});
    }
}
