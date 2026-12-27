#include <cmath>
#include <limits>

#include <doctest.h>

#include <tgm/tgm.h>

namespace {
    using namespace tgm;

    TEST_CASE("Circle contacts measure signed gaps and orient normals from first to second") {
        constexpr Circlef a{{1, 2}, 2.f};
        constexpr Circlef b{{4, 6}, 3.f};
        static_assert(contact_distance(a, b) == 5.f);
        static_assert(contact_distance(b, a) == 5.f);

        const CircleContactf forward = contact(a, b);
        const auto reverse = contact(b, a);
        CHECK(forward.delta == Vec2f{3, 4});
        CHECK(forward.distance == 5.f);
        CHECK(forward.gap == 0.f);
        CHECK(forward.tolerance == 0.f);
        CHECK(forward.touching());
        CHECK(forward.normal_or({}) == Vec2f{0.6f, 0.8f});
        CHECK(reverse.delta == -forward.delta);
        CHECK(reverse.gap == forward.gap);
        CHECK(reverse.normal_or({}) == -forward.normal_or({}));

        const auto overlap = contact(a, Circlef{b.center, 4.f});
        CHECK(overlap.gap == -1.f);
        CHECK(overlap.touching());
        CHECK_FALSE(overlap.at_gap(0.f));
        CHECK(overlap.below_gap(0.f));
    }

    TEST_CASE("Coincident centers use the caller's fallback, including point circles") {
        constexpr Circled a{{2, -3}, 4.};
        constexpr Circled point{a.center, 0.};
        const CircleContactd nested = contact(a, point);
        CHECK(nested.distance == 0.);
        CHECK(nested.gap == -4.);
        CHECK(nested.normal_or({0, -1}) == Vec2d{0, -1});
        CHECK(contact(point, point).touching());
        CHECK(contact(point, point).normal_or({1, 0}) == Vec2d{1, 0});
    }

    TEST_CASE("A linear tolerance includes the boundary without changing the measured gap") {
        constexpr Circled a{{}, 2.};
        constexpr Circled b{{6, 0}, 3.};
        static_assert(!intersects(a, b));
        static_assert(!intersects(a, b, 0.5));
        static_assert(intersects(a, b, 1.) && intersects(b, a, 1.));

        const auto strict = contact(a, b);
        const auto relaxed = contact(a, b, 1.);
        CHECK_FALSE(strict.touching());
        CHECK(relaxed.touching());
        CHECK(relaxed.gap == 1.);
        CHECK(relaxed.gap == strict.gap);
        CHECK(relaxed.distance == strict.distance);
        CHECK(relaxed.normal_or({}) == strict.normal_or({}));
        CHECK_FALSE(contact(a, b, 0.5).touching());
    }

    TEST_CASE("Minimum clearance accepts the whole tolerance band on both sides") {
        constexpr Circlef a{{0, 0}, 2.f};
        const auto query = [&](float x) -> CircleContactf {
            return contact(a, Circlef{{x, 0}, 3.f}, 0.25f);
        };
        CHECK(query(6.75f).at_gap(2.f));
        CHECK_FALSE(query(6.75f).below_gap(2.f));
        CHECK(query(7.25f).at_gap(2.f));
        CHECK_FALSE(query(7.25f).below_gap(2.f));
        const auto closer = query(std::nextafter(6.75f, 0.f));
        CHECK_FALSE(closer.at_gap(2.f));
        CHECK(closer.below_gap(2.f));
        const auto farther = query(std::nextafter(7.25f, 8.f));
        CHECK_FALSE(farther.at_gap(2.f));
        CHECK_FALSE(farther.below_gap(2.f));
    }

    TEST_CASE("The caller chooses the scale for large-coordinate contact and clearance") {
        constexpr Tolerancef policy{0.0001f, std::numeric_limits<float>::epsilon()};
        constexpr Circlef a{{2200, 720}, 16.f};
        const Circlef near{{std::nextafter(2172.f, 0.f), 720.f}, 12.f};
        const Circlef far{{2171.999f, 720.f}, 12.f};
        const float tolerance = policy.at(a.center.x());
        CHECK_FALSE(contact(a, near, policy.absolute).touching());
        CHECK(contact(a, near, tolerance).touching());
        CHECK(intersects(a, near, tolerance));
        CHECK_FALSE(contact(a, far, tolerance).touching());
        CHECK_FALSE(intersects(a, far, tolerance));

        const Circlef rounded{{std::nextafter(2308.f, 2200.f), 720.f}, 12.f};
        const auto pair = contact(a, rounded, policy.at(rounded.center.x()));
        REQUIRE(pair.gap < 80.f);
        CHECK_FALSE(pair.below_gap(80.f));
        CHECK(pair.at_gap(80.f));
    }

    TEST_CASE("The squared intersection test widens both radii before adding tolerance") {
        constexpr Circlef a{{}, 16'777'216.f};
        constexpr Circlef b{{16'777'218.f, 0}, 1.f};
        static_assert(!intersects(a, b));
        static_assert(intersects(a, b, 1.f));
        CHECK_FALSE(intersects(a, b, 0.5f));
        CHECK(intersects(b, a, 1.f));
    }

    TEST_CASE("A widened comparison can resolve a gap lost in a float contact measurement") {
        constexpr Circlef a{{-1, 0}, 16'777'216.f};
        constexpr Circlef b{{16'777'216.f, 0}, 0.f};
        static_assert(!intersects(a, b));
        static_assert(intersects(a, b, 1.f));
        CHECK(contact(a, b).gap == 0.f);
    }
}
