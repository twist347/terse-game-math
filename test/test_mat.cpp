#include <array>
#include <bit>
#include <concepts>
#include <format>
#include <sstream>

#include <doctest.h>

#include "tgm/tgm.h"

using tgm::Mat2f;
using tgm::Mat3f;
using tgm::Mat4f;
using tgm::Mat3d;
using tgm::Mat4d;
using tgm::Vec3d;
using tgm::Vec2f;
using tgm::Vec3f;
using tgm::Vec4f;

namespace {
    // rows: [1 2 3; 0 1 4; 5 6 0], determinant 1, so the inverse is exact in float
    constexpr Mat3f g_m{
        Vec3f{1.f, 0.f, 5.f},
        Vec3f{2.f, 1.f, 6.f},
        Vec3f{3.f, 4.f, 0.f},
    };

    constexpr Mat3f g_m_inv{
        Vec3f{-24.f, 20.f, -5.f},
        Vec3f{18.f, -15.f, 4.f},
        Vec3f{5.f, -4.f, 1.f},
    };

    constexpr Mat2f g_ab{Vec2f{1.f, 3.f}, Vec2f{2.f, 4.f}}; // rows [1 2; 3 4]
    constexpr Mat2f g_cd{Vec2f{5.f, 7.f}, Vec2f{6.f, 8.f}}; // rows [5 6; 7 8]
    constexpr Mat3f g_zero;

    constexpr float g_eps = 1e-5f;
}

// ============================================================================
// compile time
// ============================================================================

// everything that is constant-evaluable with an exact result is checked here.
// rotation, look_at and perspective are absent because std::cos, std::sin and
// std::tan become constexpr only in C++26 -- those live in the runtime section

namespace {
    static_assert(g_zero[0, 0] == 0.f);                              // zero, NOT identity
    static_assert(g_zero == Mat3f{Vec3f{}, Vec3f{}, Vec3f{}});
    static_assert(Mat3f::identity() == Mat3f::diagonal(Vec3f{1.f, 1.f, 1.f}));
    static_assert(Mat3f::diagonal(Vec3f{1.f, 2.f, 3.f})[2, 2] == 3.f);

    // element access is in math order
    static_assert(g_m[0, 0] == 1.f);
    static_assert(g_m[0, 2] == 3.f);
    static_assert(g_m[2, 0] == 5.f);
    static_assert(g_m.row(0) == Vec3f{1.f, 2.f, 3.f});
    static_assert(g_m.row(2) == Vec3f{5.f, 6.f, 0.f});
    static_assert(g_m.col(0) == Vec3f{1.f, 0.f, 5.f});
    static_assert(g_m.col(2) == Vec3f{3.f, 4.f, 0.f});

    // col returns a reference, so it writes through
    static_assert([] {
        Mat3f m = g_m;
        m.col(1) = Vec3f{7.f, 7.f, 7.f};
        return m.row(0);
    }() == Vec3f{1.f, 7.f, 3.f});

    static_assert(g_m.top_left<2, 2>() == Mat2f{Vec2f{1.f, 0.f}, Vec2f{2.f, 1.f}});
    static_assert(g_m.top_left<1, 1>()[0, 0] == 1.f);

    static_assert(g_ab + g_ab == g_ab * 2.f);
    static_assert(g_ab - g_ab == Mat2f{});
    static_assert(2.f * g_ab == g_ab * 2.f);
    static_assert((g_ab * 2.f) / 2.f == g_ab);
    static_assert(-g_ab == g_ab * -1.f);

    // * is the matrix product, not componentwise
    static_assert(g_ab * g_cd == Mat2f{Vec2f{19.f, 43.f}, Vec2f{22.f, 50.f}});
    static_assert(g_ab * g_cd != g_cd * g_ab);
    static_assert(g_ab * Mat2f::identity() == g_ab);
    static_assert(Mat2f::identity() * g_ab == g_ab);

    // every compound assignment, back to where it started
    static_assert([] {
        Mat2f m = g_ab;
        m += g_cd;
        m -= g_cd;
        m *= 2.f;
        m /= 2.f;
        m *= Mat2f::identity();
        return m;
    }() == g_ab);

    // matvec is a linear combination of columns
    static_assert(g_m * Vec3f{1.f, 0.f, 0.f} == g_m.col(0));
    static_assert(g_m * Vec3f{0.f, 1.f, 0.f} == g_m.col(1));
    static_assert(g_m * Vec3f{1.f, 1.f, 1.f} == g_m.col(0) + g_m.col(1) + g_m.col(2));
    static_assert(g_m * Vec3f{1.f, 2.f, 3.f} == Vec3f{14.f, 14.f, 17.f});

    // non-square shapes compose
    constexpr tgm::Mat<float, 2, 3> g_wide{Vec2f{1.f, 4.f}, Vec2f{2.f, 5.f}, Vec2f{3.f, 6.f}};

    static_assert(std::same_as<decltype(transpose(g_wide)), tgm::Mat<float, 3, 2> >);
    static_assert(std::same_as<decltype(g_wide * tgm::Mat<float, 3, 4>{}), tgm::Mat<float, 2, 4> >);
    static_assert(transpose(g_wide)[2, 0] == g_wide[0, 2]);
    static_assert(transpose(transpose(g_wide)) == g_wide);
    static_assert(g_wide * Vec3f{1.f, 0.f, 0.f} == Vec2f{1.f, 4.f});

    static_assert(transpose(transpose(g_m)) == g_m);
    static_assert(transpose(g_m).row(0) == g_m.col(0));
    static_assert(transpose(Mat3f::identity()) == Mat3f::identity());

    static_assert(tgm::determinant(Mat3f::identity()) == 1.f);
    static_assert(tgm::determinant(g_m) == 1.f);
    static_assert(tgm::determinant(Mat2f{Vec2f{3.f, 4.f}, Vec2f{8.f, 6.f}}) == -14.f);
    static_assert(tgm::determinant(tgm::scale(Vec3f{2.f, 3.f, 4.f})) == 24.f);
    static_assert(tgm::determinant(tgm::translation(Vec3f{5.f, 6.f, 7.f})) == 1.f);
    static_assert(tgm::determinant(g_zero) == 0.f);

    // inverse. exact here because the determinant is 1
    static_assert(inverse(g_m) == g_m_inv);
    static_assert(g_m * inverse(g_m) == Mat3f::identity());
    static_assert(inverse_or(g_zero, g_m) == g_m); // singular: the fallback
    static_assert(inverse_or(g_m, g_zero) == g_m_inv);

    static_assert(tgm::approx_eq(g_m, g_m));

    // normal_matrix survives non-uniform scale, the model matrix does not.
    // n is perpendicular to the tangent t, and has to stay that way
    constexpr Vec3f g_n{0.f, 1.f, 1.f};
    constexpr Vec3f g_t{0.f, 1.f, -1.f};
    constexpr auto g_squash = tgm::scale(Vec3f{1.f, 1.f, 4.f});
    constexpr auto g_linear = g_squash.top_left<3, 3>();

    static_assert(dot(g_n, g_t) == 0.f);
    static_assert(tgm::normal_matrix(g_squash) == Mat3f::diagonal(Vec3f{1.f, 1.f, 0.25f}));
    static_assert(dot(tgm::normal_matrix(g_squash) * g_n, g_linear * g_t) == 0.f);
    static_assert(dot(g_linear * g_n, g_linear * g_t) != 0.f);

    // the double aliases, so that they are instantiated at least once
    static_assert(inverse(Mat3d::diagonal(Vec3d{1.0, 2.0, 4.0})) == Mat3d::diagonal(Vec3d{1.0, 0.5, 0.25}));
    static_assert(tgm::determinant(Mat4d::identity()) == 1.0);

    constexpr auto g_offset = tgm::translation(Vec2f{10.f, -5.f});
    constexpr auto g_scale = tgm::scale(Vec2f{2.f, 3.f});
    constexpr auto g_point = Vec2f{4.f, 3.f}.xyz(1.f);
    constexpr auto g_direction = Vec2f{4.f, 3.f}.xyz(0.f);
    static_assert(g_offset * g_point == Vec3f{14.f, -2.f, 1.f});
    static_assert(g_offset * g_direction == g_direction);
    static_assert(g_scale * g_point == Vec3f{8.f, 9.f, 1.f});
    static_assert(g_offset * g_scale * g_point == Vec3f{18.f, 4.f, 1.f});
    static_assert(tgm::scale(tgm::Vec2d{2.0}) == Mat3d::diagonal(Vec3d{2.0, 2.0, 1.0}));

    constexpr auto g_affine2 = g_offset * g_scale;
    static_assert(tgm::transform_point(g_affine2, Vec2f{4.f, 3.f}) == Vec2f{18.f, 4.f});
    static_assert(tgm::transform_vector(g_affine2, Vec2f{4.f, 3.f}) == Vec2f{8.f, 9.f});

    constexpr auto g_affine3 = tgm::translation(Vec3f{1.f, 2.f, 3.f}) * g_squash;
    static_assert(tgm::transform_point(g_affine3, Vec3f{2.f, 3.f, 4.f}) == Vec3f{3.f, 5.f, 19.f});
    static_assert(tgm::transform_vector(g_affine3, Vec3f{2.f, 3.f, 4.f}) == Vec3f{2.f, 3.f, 16.f});

    // translation moves points and leaves directions alone
    static_assert(tgm::translation(Vec3f{1.f, 2.f, 3.f}) * Vec4f{10.f, 20.f, 30.f, 1.f}
                  == Vec4f{11.f, 22.f, 33.f, 1.f});
    static_assert(tgm::translation(Vec3f{1.f, 2.f, 3.f}) * Vec4f{10.f, 20.f, 30.f, 0.f}
                  == Vec4f{10.f, 20.f, 30.f, 0.f});

    static_assert(tgm::scale(Vec3f{2.f, 3.f, 4.f}) * Vec4f{1.f, 1.f, 1.f, 1.f} == Vec4f{2.f, 3.f, 4.f, 1.f});
    static_assert(tgm::scale(Vec3f{2.f}) * Vec4f{1.f, 1.f, 1.f, 1.f} == Vec4f{2.f, 2.f, 2.f, 1.f});

    // ortho puts depth in [0, 1] without a divide
    constexpr auto g_ortho = tgm::ortho(-2.f, 2.f, -1.f, 1.f, 1.f, 100.f);

    static_assert(tgm::approx_eq(g_ortho * Vec4f{2.f, 1.f, -1.f, 1.f}, Vec4f{1.f, 1.f, 0.f, 1.f}, g_eps));
    static_assert(tgm::approx_eq(g_ortho * Vec4f{-2.f, -1.f, -100.f, 1.f}, Vec4f{-1.f, -1.f, 1.f, 1.f}, g_eps));
    static_assert(tgm::approx_eq(g_ortho * Vec4f{0.f, 0.f, -1.f, 1.f}, Vec4f{0.f, 0.f, 0.f, 1.f}, g_eps));

    // viewport maps NDC to pixels and leaves depth alone
    constexpr auto g_vp = tgm::viewport(0.f, 0.f, 800.f, 600.f);

    static_assert(g_vp * Vec4f{-1.f, -1.f, 0.f, 1.f} == Vec4f{0.f, 0.f, 0.f, 1.f});
    static_assert(g_vp * Vec4f{1.f, 1.f, 1.f, 1.f} == Vec4f{800.f, 600.f, 1.f, 1.f});
    static_assert(g_vp * Vec4f{0.f, 0.f, 0.5f, 1.f} == Vec4f{400.f, 300.f, 0.5f, 1.f});
    static_assert(tgm::viewport(100.f, 50.f, 800.f, 600.f) * Vec4f{-1.f, -1.f, 0.f, 1.f}
                  == Vec4f{100.f, 50.f, 0.f, 1.f});
}

// ============================================================================
// runtime
// ============================================================================

TEST_CASE("mat: storage is column-major and contiguous") {
    // Inspect the complete object representation without indexing beyond the first column.
    const auto t = tgm::translation(Vec3f{1.f, 2.f, 3.f});
    CHECK(t.data() == t.col(0).data());
    const auto p = std::bit_cast<std::array<float, 16>>(t);

    CHECK(p[0] == 1.f);
    CHECK(p[12] == 1.f); // this is the layout glUniformMatrix4fv expects
    CHECK(p[13] == 2.f); // with transpose = GL_FALSE
    CHECK(p[14] == 3.f);
    CHECK(p[15] == 1.f);
}

TEST_CASE("mat: 2D rotation maps positive X to positive Y at a quarter turn") {
    const auto turn = tgm::rotation(tgm::radians(90.f));
    CHECK(tgm::approx_eq(turn * Vec3f{1.f, 0.f, 1.f}, Vec3f{0.f, 1.f, 1.f}, g_eps));
    CHECK(tgm::approx_eq(turn * Vec3f{0.f, 1.f, 0.f}, Vec3f{-1.f, 0.f, 0.f}, g_eps));
}

TEST_CASE("mat: 2D transforms compose right to left and round-trip through the inverse") {
    const auto m = tgm::translation(tgm::Vec2d{10.0, -5.0})
                   * tgm::rotation(tgm::radians(-90.0))
                   * tgm::scale(tgm::Vec2d{2.0, 3.0});
    constexpr auto p = tgm::Vec2d{4.0, 3.0}.xyz(1.0);
    CHECK(tgm::approx_eq(m * p, Vec3d{19.0, -13.0, 1.0}, 1e-12));
    CHECK(tgm::approx_eq(inverse(m) * (m * p), p, 1e-12));
}

TEST_CASE("mat: a 2D camera maps its center to the screen offset and rotates directions") {
    constexpr tgm::Vec2d center{2560.0, 1440.0};
    constexpr tgm::Vec2d offset{960.0, 540.0};
    constexpr tgm::Vec2d delta{100.0, -50.0};
    const double a = tgm::radians(37.0);
    const auto view = tgm::translation(offset) * tgm::rotation(a)
                      * tgm::scale(tgm::Vec2d{1.5}) * tgm::translation(-center);

    CHECK(tgm::approx_eq(transform_point(view, center), offset, 1e-12));
    CHECK(tgm::approx_eq(transform_vector(view, delta), tgm::rotate(delta, a) * 1.5, 1e-12));
    const auto screen = transform_point(view, center + delta);
    CHECK(tgm::approx_eq(transform_point(inverse(view), screen), center + delta, 1e-12));
}

TEST_CASE("mat: rotation") {
    constexpr Vec4f x{1.f, 0.f, 0.f, 1.f};
    constexpr Vec4f y{0.f, 1.f, 0.f, 1.f};
    constexpr Vec4f z{0.f, 0.f, 1.f, 1.f};
    const float quarter = tgm::radians(90.f);

    SUBCASE("each axis turns the next one into the one after it") {
        CHECK(tgm::approx_eq(tgm::rotation_z(quarter) * x, y, g_eps));
        CHECK(tgm::approx_eq(tgm::rotation_x(quarter) * y, z, g_eps));
        CHECK(tgm::approx_eq(tgm::rotation_y(quarter) * z, x, g_eps));
    }

    SUBCASE("the axis itself is fixed") {
        CHECK(tgm::approx_eq(tgm::rotation_z(quarter) * z, z, g_eps));
    }

    SUBCASE("Rodrigues agrees with the axis-aligned forms") {
        const float a = tgm::radians(37.f);
        CHECK(tgm::approx_eq(tgm::rotation(Vec3f{1.f, 0.f, 0.f}, a), tgm::rotation_x(a), g_eps));
        CHECK(tgm::approx_eq(tgm::rotation(Vec3f{0.f, 1.f, 0.f}, a), tgm::rotation_y(a), g_eps));
        CHECK(tgm::approx_eq(tgm::rotation(Vec3f{0.f, 0.f, 1.f}, a), tgm::rotation_z(a), g_eps));
    }

    SUBCASE("the double alias goes through libm too") {
        const auto m = tgm::rotation_z(tgm::radians(90.0));
        CHECK(tgm::approx_eq(m * tgm::Vec<double, 4>{1.0, 0.0, 0.0, 1.0},
                             tgm::Vec<double, 4>{0.0, 1.0, 0.0, 1.0}, 1e-12));
    }

    SUBCASE("a rotation is orthonormal: the transpose is the inverse") {
        const auto m = tgm::rotation(normalize(Vec3f{1.f, 2.f, 3.f}), tgm::radians(37.f));
        CHECK(tgm::approx_eq(transpose(m) * m, Mat4f::identity(), g_eps));
        CHECK(tgm::determinant(m) == doctest::Approx(1.f));
    }
}

TEST_CASE("mat: inverse round-trips on a transform chain") {
    const auto m = tgm::translation(Vec3f{1.f, 2.f, 3.f})
                   * tgm::rotation(normalize(Vec3f{1.f, 2.f, 3.f}), tgm::radians(37.f))
                   * tgm::scale(Vec3f{2.f, 0.5f, 3.f});

    CHECK(tgm::approx_eq(m * inverse(m), Mat4f::identity(), g_eps));
    CHECK(tgm::approx_eq(inverse(m) * m, Mat4f::identity(), g_eps));
}

TEST_CASE("mat: look_at builds a right-handed view facing -Z") {
    constexpr Vec3f eye{0.f, 0.f, 5.f};
    const auto view = tgm::look_at(eye, Vec3f{}, Vec3f{0.f, 1.f, 0.f});

    SUBCASE("the eye lands at the origin and the target on -Z") {
        CHECK(tgm::approx_eq(view * Vec4f{eye.x(), eye.y(), eye.z(), 1.f}, Vec4f{0.f, 0.f, 0.f, 1.f}, g_eps));
        CHECK(tgm::approx_eq(view * Vec4f{0.f, 0.f, 0.f, 1.f}, Vec4f{0.f, 0.f, -5.f, 1.f}, g_eps));
    }

    SUBCASE("world up stays up and world right stays right") {
        CHECK(tgm::approx_eq(view * Vec4f{0.f, 1.f, 0.f, 0.f}, Vec4f{0.f, 1.f, 0.f, 0.f}, g_eps));
        CHECK(tgm::approx_eq(view * Vec4f{1.f, 0.f, 0.f, 0.f}, Vec4f{1.f, 0.f, 0.f, 0.f}, g_eps));
    }

    SUBCASE("a view matrix is invertible back to world space") {
        CHECK(tgm::approx_eq(inverse(view) * Vec4f{0.f, 0.f, 0.f, 1.f},
                             Vec4f{eye.x(), eye.y(), eye.z(), 1.f}, g_eps));
    }
}

TEST_CASE("mat: perspective puts depth in [0, 1]") {
    constexpr float z_near = 1.f;
    constexpr float z_far = 100.f;
    const auto p = tgm::perspective(tgm::radians(90.f), 2.f, z_near, z_far);

    const auto ndc = [&](const Vec4f &v) {
        const auto clip = p * v;
        return clip.xyz() / clip.w();
    };

    SUBCASE("the near plane is 0 and the far plane is 1") {
        CHECK(tgm::approx_eq(ndc(Vec4f{0.f, 0.f, -z_near, 1.f}).z(), 0.f, g_eps));
        CHECK(tgm::approx_eq(ndc(Vec4f{0.f, 0.f, -z_far, 1.f}).z(), 1.f, g_eps));
    }

    SUBCASE("the field of view lands on the edges of the cube") {
        // fovy 90 means the half-extent equals the distance; aspect widens x
        CHECK(tgm::approx_eq(ndc(Vec4f{0.f, 10.f, -10.f, 1.f}).y(), 1.f, g_eps));
        CHECK(tgm::approx_eq(ndc(Vec4f{20.f, 0.f, -10.f, 1.f}).x(), 1.f, g_eps));
        CHECK(tgm::approx_eq(ndc(Vec4f{0.f, 0.f, -10.f, 1.f}).xy(), Vec2f{}, g_eps));
    }

    SUBCASE("w carries the view-space depth, which is what makes it a perspective divide") {
        CHECK(tgm::approx_eq((p * Vec4f{0.f, 0.f, -7.f, 1.f}).w(), 7.f, g_eps));
    }
}

TEST_CASE("mat: the whole pipeline agrees with itself") {
    const auto model = tgm::translation(Vec3f{1.f, 0.f, 0.f}) * tgm::rotation_z(tgm::radians(90.f));
    const auto view = tgm::look_at(Vec3f{0.f, 0.f, 5.f}, Vec3f{}, Vec3f{0.f, 1.f, 0.f});
    const auto proj = tgm::perspective(tgm::radians(60.f), 16.f / 9.f, 0.1f, 100.f);
    const auto vp = tgm::viewport(0.f, 0.f, 1600.f, 900.f);

    constexpr Vec4f local{1.f, 0.f, 0.f, 1.f};

    SUBCASE("model puts the point where the factors say") {
        // rotation_z by 90 takes +x to +y, then translation shifts by +x
        CHECK(tgm::approx_eq(model * local, Vec4f{1.f, 1.f, 0.f, 1.f}, g_eps));
    }

    SUBCASE("a composed matrix equals applying the factors one at a time") {
        const auto mvp = proj * view * model;
        CHECK(tgm::approx_eq(mvp * local, proj * (view * (model * local)), g_eps));
    }

    SUBCASE("the point lands on screen, in front of the camera") {
        const auto clip = proj * view * model * local;
        REQUIRE(clip.w() > 0.f);

        const auto ndc = clip.xyz() / clip.w();
        CHECK(tgm::abs(ndc.xy()) == tgm::clamp(tgm::abs(ndc.xy()), 0.f, 1.f));
        CHECK(ndc.z() >= 0.f);
        CHECK(ndc.z() <= 1.f);

        const auto screen = vp * ndc.xyzw(1.f);
        CHECK(screen.x() >= 0.f);
        CHECK(screen.x() <= 1600.f);
        CHECK(screen.y() >= 0.f);
        CHECK(screen.y() <= 900.f);
    }
}

TEST_CASE("mat: formatting prints rows, aligned by column width") {
    constexpr Mat2f m{Vec2f{10.f, 3.f}, Vec2f{2.f, 4.f}};

    CHECK(std::format("{}", m) == "[ 10  2 ]\n[  3  4 ]");

    SUBCASE("the stream operator cannot drift from the formatter") {
        std::ostringstream os;
        os << m;
        CHECK(os.str() == std::format("{}", m));
    }
}
