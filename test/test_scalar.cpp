#include <cmath>

#include <doctest.h>

#include <tgm/tgm.h>

namespace {
    using namespace tgm;

    static_assert(Tolerancef{}.at(4096.f) == 0.f);
    static_assert(Tolerancef{0.25f, 0.125f}.at(0.f) == 0.25f);
    static_assert(Tolerancef{0.25f, 0.125f}.at(1.f) == 0.25f);
    static_assert(Toleranced{0.25, 0.125}.at(-4.) == 0.5);

    static_assert(saturate(-1.f) == 0.f && saturate(2.f) == 1.f);
    static_assert(saturate(0.25) == 0.25);
    static_assert(inverse_lerp(10., 2., 8.) == 0.25);
    static_assert(remap(2., 0., 1., 10., 20.) == 30.);
    static_assert(remap(0.25, 0., 1., 20., 0.) == 15.);
    static_assert(smoothstep(-1.f) == 0.f && smoothstep(2.f) == 1.f);
    static_assert(smoothstep(0.25) == 0.15625);
    static_assert(smoothstep(10., 20., 15.) == 0.5);
    static_assert(smootherstep(0.25) == 0.103515625);
    static_assert(smootherstep(-1.) == 0. && smootherstep(2.) == 1.);
    static_assert(smootherstep(0.99573f) <= 1.f);

    TEST_CASE("Wrapping uses a half-open interval with either sign of offset") {
        CHECK(wrap(5.f, -3.f, 5.f) == -3.f);
        CHECK(wrap(-3., -3., 5.) == -3.);
        CHECK(wrap(-20., -3., 5.) == 4.);
        CHECK(wrap(20., -3., 5.) == 4.);
        CHECK(wrap(-30., 10., 20.) == 10.);
        CHECK(wrap(1.e-10f, -1.f, 1.f) == 1.e-10f);
    }

    TEST_CASE("Angle interpolation takes the short path through the wrap boundary") {
        CHECK(wrap_angle(pi<float>) == -pi<float>);
        CHECK(wrap_angle(-pi<double>) == -pi<double>);
        CHECK(wrap_angle(tau<double>) == 0.);
        CHECK(wrap_angle(-1.e-9f) == -1.e-9f);
        CHECK(delta_angle(0., pi<double>) == -pi<double>);
        const auto start = radians(170.);
        const auto end = radians(-170.);
        CHECK(approx_eq(delta_angle(start, end), radians(20.)));
        CHECK(approx_eq(delta_angle(end, start), radians(-20.)));
        CHECK(approx_eq(std::abs(lerp_angle(start, end, 0.5)), pi<double>));
        CHECK(approx_eq(lerp_angle(end, start, 1.), start));
    }
}
