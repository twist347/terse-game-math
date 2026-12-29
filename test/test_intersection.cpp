#include <cmath>
#include <initializer_list>

#include <doctest.h>

#include <tgm/tgm.h>

namespace {
    using namespace tgm;

    TEST_CASE("Tangency counts and a one-float gap separates circles far from the origin") {
        constexpr Circlef a{{65536.f, -4096.f}, 3.f};
        constexpr Circlef b{{65541.f, -4096.f}, 2.f};
        static_assert(intersects(a, b) && intersects(b, a));
        static_assert(contains(a, Vec2f{65539.f, -4096.f}));
        auto neighbor = b;
        neighbor.center.x() = std::nextafter(b.center.x(), 0.f);
        CHECK(intersects(a, neighbor));
        neighbor.center.x() = std::nextafter(b.center.x(), 70000.f);
        CHECK_FALSE(intersects(a, neighbor));
        CHECK(intersects(a, Circlef{a.center, 0}));
        CHECK_FALSE(contains(Circlef{}, Vec2f{1.e-25f, 0}));
        CHECK_FALSE(intersects(Circlef{{}, 1.e20f}, Circlef{{3.e20f, 0}, 1.e20f}));
    }

    TEST_CASE("Rectangles include their edges, corners and zero-area subrectangles") {
        constexpr Rectanglef rect{{1, 2}, {10, 6}};
        static_assert(contains(rect, Vec2f{11, 8}));
        static_assert(contains(rect, Rectanglef{{11, 8}, {}}));
        CHECK_FALSE(contains(rect, Vec2f{12, 8}));
        CHECK(intersects(rect, Rectanglef{{11, 8}, {2, 2}}));
        CHECK_FALSE(intersects(rect, Rectanglef{{12, 8}, {2, 2}}));
        CHECK(contains(rect, Circlef{{4, 5}, 3}));
        CHECK_FALSE(contains(rect, Circlef{{4, 5}, 3.25f}));
        CHECK(intersects(rect, Circlef{{4, 5}, 0}));
        CHECK(intersects(Circlef{{14, 12}, 5}, rect));
        CHECK(intersects(rect, Circlef{{14, 12}, 5}));
        CHECK_FALSE(intersects(rect, Circlef{{14, 12}, 4.99f}));
    }

    TEST_CASE("Triangle containment includes edges and handles collapsed vertices") {
        constexpr Triangle2d tri{{0, 0}, {0, 4}, {4, 0}};
        static_assert(contains(tri, Vec2d{1, 1}));
        static_assert(contains(Triangle2d{tri.c, tri.b, tri.a}, Vec2d{1, 1}));
        CHECK(contains(tri, tri.a));
        CHECK(contains(tri, Vec2d{2, 2}));
        CHECK_FALSE(contains(tri, Vec2d{3, 3}));
        constexpr Triangle2f flat{{1, 1}, {2, 2}, {3, 3}};
        CHECK(contains(flat, Vec2f{2.5f, 2.5f}));
        CHECK_FALSE(contains(flat, Vec2f{4, 4}));
        CHECK_FALSE(contains(flat, Vec2f{1, 3}));
        CHECK(contains(Triangle2f{}, Vec2f{}));
        CHECK_FALSE(contains(Triangle2f{}, Vec2f{1, 0}));
    }

    TEST_CASE("Segment intersections include crossing, endpoints and collinear overlap") {
        constexpr Segment2f edge{{0, 0}, {4, 4}};
        static_assert(intersects(edge, Segment2f{{0, 4}, {4, 0}}));
        CHECK(intersects(edge, Segment2f{{4, 4}, {5, 0}}));
        CHECK(intersects(edge, Segment2f{{5, 5}, {2, 2}}));
        CHECK_FALSE(intersects(edge, Segment2f{{5, 5}, {6, 6}}));
        CHECK_FALSE(intersects(edge, Segment2f{{0, 1}, {4, 5}}));
        CHECK(intersects(edge, Segment2f{{2, 2}, {2, 2}}));
        CHECK_FALSE(intersects(edge, Segment2f{{2, 3}, {2, 3}}));
        CHECK(intersects(Segment2f{}, Segment2f{}));
    }

    TEST_CASE("Segment clipping returns entry and exit in the direction of travel") {
        constexpr Aabb2f box{{2, 1}, {6, 3}};
        constexpr Segment2f path{{0, 2}, {16, 2}};
        constexpr auto hit = clip(path, box);
        static_assert(intersects(path, box) && intersects(box, path));
        static_assert(hit && hit->enter == 0.125f && hit->exit == 0.375f);
        CHECK(path.at(hit->enter) == Vec2f{2, 2});
        CHECK(path.at(hit->exit) == Vec2f{6, 2});

        const auto reverse = clip(Segment2f{path.end, path.start}, box);
        REQUIRE(reverse.has_value());
        CHECK(reverse->enter == 1.f - hit->exit);
        CHECK(reverse->exit == 1.f - hit->enter);
    }

    TEST_CASE("Clipping respects the segment endpoints and rejects disjoint slab intervals") {
        constexpr Aabb2d box{{1, 1}, {3, 3}};
        constexpr auto inside = clip(Segment2d{{1, 2}, {2, 3}}, box);
        static_assert(inside && inside->enter == 0. && inside->exit == 1.);
        const auto leaving = clip(Segment2d{{2, 2}, {2, 6}}, box);
        REQUIRE(leaving.has_value());
        CHECK(leaving->enter == 0.);
        CHECK(leaving->exit == 0.25);
        const auto arriving = clip(Segment2d{{2, 6}, {2, 2}}, box);
        REQUIRE(arriving.has_value());
        CHECK(arriving->enter == 0.75);
        CHECK(arriving->exit == 1.);
        CHECK_FALSE(clip(Segment2d{{-2, 2}, {0, 2}}, box));

        constexpr Segment2d miss{{0, 0}, {4, 4}};
        constexpr Aabb2d offset{{1, 3}, {2, 4}};
        static_assert(intersects(bounds(miss), offset));
        static_assert(!intersects(miss, offset) && !intersects(offset, miss));
        CHECK_FALSE(clip(miss, offset));
    }

    TEST_CASE("Segment clipping includes a single corner, an endpoint and an entire edge") {
        constexpr Aabb2f box{{1, 1}, {3, 3}};
        const auto corner = clip(Segment2f{{0, 2}, {2, 0}}, box);
        REQUIRE(corner.has_value());
        CHECK(corner->enter == 0.5f);
        CHECK(corner->exit == corner->enter);
        const auto endpoint = clip(Segment2f{{0, 0}, {1, 1}}, box);
        REQUIRE(endpoint.has_value());
        CHECK(endpoint->enter == 1.f);
        CHECK(endpoint->exit == 1.f);
        const auto edge = clip(Segment2f{{0, 1}, {4, 1}}, box);
        REQUIRE(edge.has_value());
        CHECK(edge->enter == 0.25f);
        CHECK(edge->exit == 0.75f);
        const float y = std::nextafter(1.f, 0.f);
        CHECK_FALSE(intersects(box, Segment2f{{0, y}, {4, y}}));
    }

    TEST_CASE("A stationary segment in a collapsed box stays inside for the full interval") {
        constexpr Aabb2d point{{3, 4}, {3, 4}};
        constexpr auto still = clip(Segment2d{{3, 4}, {3, 4}}, point);
        static_assert(still && still->enter == 0. && still->exit == 1.);
        CHECK_FALSE(clip(Segment2d{{3, 5}, {3, 5}}, point));
        const auto crossing = clip(Segment2d{{3, 0}, {3, 8}}, point);
        REQUIRE(crossing.has_value());
        CHECK(crossing->enter == 0.5);
        CHECK(crossing->exit == 0.5);
    }

    TEST_CASE("Segment clipping combines all axes in three dimensions") {
        constexpr Aabb3d box{{1, 1, 3}, {7, 5, 6}};
        constexpr Segment3d diagonal{{0, 0, 0}, {8, 8, 8}};
        const auto hit = clip(diagonal, box);
        REQUIRE(hit.has_value());
        CHECK(hit->enter == 0.375);
        CHECK(hit->exit == 0.625);
        CHECK_FALSE(intersects(box, Segment3d{{0, 0, 7}, {8, 8, 7}}));
    }

    TEST_CASE("Clipping compares widened parameters before rounding the result to float") {
        constexpr Segment2f path{{-16'777'216.f, -16'777'216.f}, {16'777'216.f, 16'777'216.f}};
        const Aabb2f miss{{0, std::nextafter(1.f, 2.f)}, {1, 2}};
        CHECK_FALSE(clip(path, miss));
        CHECK(intersects(path, Aabb2f{{0, 1}, {1, 2}}));
    }

    TEST_CASE("Spatial queries account for the third coordinate") {
        constexpr Spheref sphere{{}, 2.f};
        static_assert(contains(sphere, Vec3f{0, 0, 2}));
        CHECK(intersects(sphere, Spheref{{0, 0, 3}, 1.f}));
        CHECK_FALSE(intersects(sphere, Spheref{{0, 0, 4}, 1.f}));
        const auto box = bounds(sphere);
        CHECK(intersects(box, Aabb3f{{1, 1, 2}, {3, 3, 4}}));
        CHECK_FALSE(intersects(box, Aabb3f{{1, 1, 3}, {3, 3, 4}}));
        CHECK(closest_point(box, Vec3f{1, -3, 5}) == Vec3f{1, -2, 2});
    }

    TEST_CASE("A ray can hit a box beyond parameter one in either direction") {
        constexpr Aabb2f box{{4, -1}, {8, 3}};
        constexpr Ray2f ray{{0, 1}, {2, 0}};
        constexpr auto hit = clip(ray, box);
        static_assert(hit && hit->enter == 2.f && hit->exit == 4.f);
        static_assert(intersects(ray, box) && intersects(box, ray));
        CHECK(ray.at(hit->enter) == Vec2f{4, 1});
        CHECK(ray.at(hit->exit) == Vec2f{8, 1});
        const auto reverse = clip(Ray2f{{10, 1}, {-2, 0}}, box);
        REQUIRE(reverse.has_value());
        CHECK(reverse->enter == 1.f);
        CHECK(reverse->exit == 3.f);
        CHECK_FALSE(clip(Ray2f{{0, 1}, {-2, 0}}, box));
        CHECK_FALSE(intersects(box, Ray2f{{0, 4}, {1, -0.f}}));
    }

    TEST_CASE("Rays include inside starts, boundary starts and single corner contacts") {
        constexpr Aabb2d box{{1, 1}, {3, 3}};
        constexpr auto inside = clip(Ray2d{{2, 2}, {0, -0.25}}, box);
        static_assert(inside && inside->enter == 0. && inside->exit == 4.);
        const auto outward = clip(Ray2d{{1, 2}, {-1, 0}}, box);
        REQUIRE(outward.has_value());
        CHECK(outward->enter == 0.);
        CHECK(outward->exit == 0.);
        const auto corner = clip(Ray2d{{0, 2}, {1, -1}}, box);
        REQUIRE(corner.has_value());
        CHECK(corner->enter == 1.);
        CHECK(corner->exit == 1.);
        CHECK_FALSE(clip(Ray2d{{0, 1}, {1, -1}}, box));
    }

    TEST_CASE("Ray clipping respects every slab and does not normalize tiny directions") {
        constexpr Aabb3f box{{1, 1, 2}, {4, 3, 2}};
        constexpr Ray3f ray{{1, 3, 0}, {0, 0, 1.e-25f}};
        const auto hit = clip(ray, box);
        REQUIRE(hit.has_value());
        CHECK(hit->enter == doctest::Approx(2.e25));
        CHECK(hit->exit == hit->enter);
        CHECK_FALSE(intersects(Ray3f{{1, 4, 0}, {0, 0, 1}}, box));
        CHECK_FALSE(intersects(Ray3f{{0, 0, 0}, {1, 1, 3}}, box));
    }

    TEST_CASE("Segment clipping returns the part inside a circle in travel order") {
        constexpr Circlef circle{{2, 1}, 2.f};
        constexpr Segment2f path{{-2, 1}, {6, 1}};
        const auto hit = clip(path, circle);
        REQUIRE(hit.has_value());
        CHECK(hit->enter == 0.25f);
        CHECK(hit->exit == 0.75f);
        CHECK(path.at(hit->enter) == Vec2f{0, 1});
        CHECK(intersects(path, circle));
        CHECK(intersects(circle, path));
        const auto from_center = clip(Segment2f{circle.center, path.start}, circle);
        REQUIRE(from_center.has_value());
        CHECK(from_center->enter == 0.f);
        CHECK(from_center->exit == 0.5f);
        const auto to_center = clip(Segment2f{path.start, circle.center}, circle);
        REQUIRE(to_center.has_value());
        CHECK(to_center->enter == 0.5f);
        CHECK(to_center->exit == 1.f);
    }

    TEST_CASE("Segment and circle contacts include tangency and both endpoints") {
        constexpr Circled disk{{}, 1.};
        const auto tangent = clip(Segment2d{{-2, 1}, {2, 1}}, disk);
        REQUIRE(tangent.has_value());
        CHECK(tangent->enter == 0.5);
        CHECK(tangent->exit == tangent->enter);
        const double above = std::nextafter(1., 2.);
        CHECK_FALSE(intersects(disk, Segment2d{{-2, above}, {2, above}}));
        const auto leaving = clip(Segment2d{{1, 0}, {2, 0}}, disk);
        REQUIRE(leaving.has_value());
        CHECK(leaving->enter == 0.);
        CHECK(leaving->exit == 0.);
        const auto arriving = clip(Segment2d{{2, 0}, {1, 0}}, disk);
        REQUIRE(arriving.has_value());
        CHECK(arriving->enter == 1.);
        CHECK(arriving->exit == 1.);
        const auto oblique = clip(Segment2d{{10.5, 10.2}, {3, 4}}, Circled{{}, 5.});
        REQUIRE(oblique.has_value());
        CHECK(oblique->enter == 1.);
        CHECK(oblique->exit == 1.);
        CHECK_FALSE(clip(Segment2d{{3, 0}, {2, 0}}, disk));
        CHECK_FALSE(clip(Segment2d{{2, 0}, {3, 0}}, disk));
    }

    TEST_CASE("A point circle or a stationary segment has well-defined clip parameters") {
        constexpr Circlef point{{1, 2}, 0.f};
        const auto crossing = clip(Segment2f{{0, 1}, {4, 5}}, point);
        REQUIRE(crossing.has_value());
        CHECK(crossing->enter == 0.25f);
        CHECK(crossing->exit == 0.25f);
        const auto still = clip(Segment2f{point.center, point.center}, point);
        REQUIRE(still.has_value());
        CHECK(still->enter == 0.f);
        CHECK(still->exit == 1.f);
        CHECK_FALSE(clip(Segment2f{}, point));
        const auto chord = clip(Segment2f{{-1, 0}, {1, 0}}, Circlef{{}, 2.f});
        REQUIRE(chord.has_value());
        CHECK(chord->enter == 0.f);
        CHECK(chord->exit == 1.f);
    }

    TEST_CASE("Circle clipping preserves the interval when scaled up or down") {
        for (const double radius: {1.e-100, 1.e100}) {
            const Segment2d path{{-2 * radius, 0}, {2 * radius, 0}};
            const auto hit = clip(path, Circled{{}, radius});
            REQUIRE(hit.has_value());
            CHECK(hit->enter == doctest::Approx(0.25));
            CHECK(hit->exit == doctest::Approx(0.75));
        }
    }

    TEST_CASE("A long segment distinguishes a small circle from a near miss") {
        constexpr Segment2f path{{-1.e12f, 0}, {1.e12f, 0}};
        const auto hit = clip(path.cast<double>(), Circled{{}, 1.});
        REQUIRE(hit.has_value());
        CHECK(hit->enter < 0.5);
        CHECK(hit->exit > 0.5);
        CHECK_FALSE(clip(path, Circlef{{0, 1.001f}, 1.f}));
        const auto tiny = clip(Segment2f{{-2.e-25f, 0}, {2.e-25f, 0}}, Circlef{{}, 1.e-25f});
        REQUIRE(tiny.has_value());
        CHECK(tiny->enter == doctest::Approx(0.25));
        CHECK(tiny->exit == doctest::Approx(0.75));
    }
}
