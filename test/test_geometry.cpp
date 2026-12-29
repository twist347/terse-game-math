#include <cmath>
#include <initializer_list>

#include <doctest.h>

#include <tgm/tgm.h>

namespace {
    using namespace tgm;

    template<typename T>
    concept HasNormal = requires(T t) { normal(t); };

    static_assert(!HasNormal<Triangle2f> && HasNormal<Triangle3f>);
    constexpr Segment2f span{{-2, 1}, {4, 9}};
    static_assert(span.displacement() == Vec2f{6, 8});
    static_assert(span.length_sq() == 100.f);
    static_assert(span.midpoint() == Vec2f{1, 5});
    static_assert(span.at(0.25f) == Vec2f{-0.5f, 3});
    static_assert(span.at(0.f) == span.start && span.at(1.f) == span.end);
    static_assert(Segment2f{{1.e9f, 0}, {1, 0}}.at(1.f) == Vec2f{1, 0});

    TEST_CASE("Closest points clamp to the domain of a segment, ray or line") {
        CHECK(span.length() == 10.f);
        constexpr Vec3d a{2, 4, 8};
        constexpr Vec3d b{4, 4, 8};
        constexpr Segment3d edge{a, b};
        constexpr Ray3d ray{a, b - a};
        constexpr Line3d line{a, b - a};
        static_assert(ray.at(2.) == Vec3d{6, 4, 8});
        static_assert(line.at(-1.) == Vec3d{0, 4, 8});

        const Vec3d behind{-1, 0, 0};
        CHECK(closest_point(line, behind) == Vec3d{-1, 4, 8});
        CHECK(closest_point(ray, behind) == a);
        CHECK(closest_point(edge, behind) == a);
        CHECK(closest_point(edge, Vec3d{3, 0, 0}) == Vec3d{3, 4, 8});
        CHECK(closest_point(edge, Vec3d{9, 0, 0}) == b);
        CHECK(closest_point(ray, Vec3d{9, 0, 0}) == Vec3d{9, 4, 8});
        CHECK(closest_point(Segment3d{b, b}, behind) == b);
    }

    TEST_CASE("Projecting onto a tiny or long float segment keeps a representable midpoint") {
        for (const float x: {1.e-25f, 1.e20f}) {
            const Segment2f s{{}, {2.f * x, 0}};
            CHECK(closest_point(s, Vec2f{x, x}) == Vec2f{x, 0});
            CHECK(closest_point(Line2f{{}, s.end}, Vec2f{x, x}) == Vec2f{x, 0});
            CHECK(closest_point(Ray2f{{}, s.end}, Vec2f{x, x}) == Vec2f{x, 0});
            CHECK(move_towards(s.start, s.end, x) == Vec2f{x, 0});
            CHECK(clamp_length(s.end, x) == Vec2f{x, 0});
        }
    }

    TEST_CASE("Rectangles and bounds use non-negative extents in window coordinates") {
        constexpr Rectanglei rect{{-6, -2}, {7, 5}};
        static_assert(rect.left() == -6 && rect.right() == 1);
        static_assert(rect.top() == -2 && rect.bottom() == 3);
        static_assert(rect.center() == Vec2i{-3, 0});
        static_assert(rect.area() == 35 && rect.perimeter() == 24);
        CHECK(bounds(rect).size() == rect.size);
        CHECK(bounds(rect).center() == rect.center());
        CHECK(closest_point(rect, Vec2i{-10, 4}) == Vec2i{-6, 3});
        CHECK(closest_point(rect, Vec2i{}) == Vec2i{});
    }

    TEST_CASE("Circles and spheres expose their own measurements") {
        constexpr Circlef circle{{1, 3}, 2};
        static_assert(circle.diameter() == 4.f);
        static_assert(circle.circumference() == 4.f * pi<float>);
        static_assert(circle.area() == 4.f * pi<float>);
        CHECK(bounds(circle).lower == Vec2f{-1, 1});
        CHECK(bounds(circle).upper == Vec2f{3, 5});

        constexpr Sphered sphere{{1, 2, 3}, 3};
        CHECK(sphere.diameter() == 6.);
        CHECK(approx_eq(sphere.volume(), 36. * pi<double>));
        CHECK(approx_eq(sphere.surface_area(), 36. * pi<double>));
        CHECK(bounds(sphere).size() == Vec3d{6.});
    }

    TEST_CASE("Triangle winding controls the signed area and the spatial normal") {
        constexpr Triangle2f tri{{1, 2}, {4, 2}, {1, 6}};
        constexpr Triangle2f reversed{tri.b, tri.a, tri.c};
        static_assert(tri.signed_area() == 6.f && reversed.signed_area() == -6.f);
        static_assert(tri.area() == reversed.area());
        CHECK(tri.perimeter() == 12.f);
        CHECK(bounds(tri).lower == Vec2f{1, 2});
        CHECK(bounds(tri).upper == Vec2f{4, 6});

        constexpr Triangle3f face{{0, 0, 1}, {3, 0, 1}, {0, 3, 1}};
        static_assert(face.centroid() == Vec3f{1, 1, 1});
        CHECK(face.area() == 4.5f);
        CHECK(normal(face) == Vec3f{0, 0, 1});
        CHECK(normal(Triangle3f{face.a, face.c, face.b}) == Vec3f{0, 0, -1});
    }

    TEST_CASE("A plane uses a point and a non-unit normal") {
        const Planed plane{{0, 1, 0}, {0, 4, 0}};
        CHECK(signed_distance(plane, Vec3d{1, -2, 3}) == -3.);
        CHECK(signed_distance(plane, Vec3d{1, 6, 3}) == 5.);
        CHECK(closest_point(plane, Vec3d{1, 6, 3}) == Vec3d{1, 1, 3});
    }

    TEST_CASE("Regular polygon vertices use radians and a circumradius") {
        const RegularPolygond square{{1, 2}, 2, 4, pi<double> / 2};
        CHECK(approx_eq(square.vertex(0), Vec2d{1, 4}));
        CHECK(approx_eq(square.vertex(1), Vec2d{-1, 2}));
        CHECK(approx_eq(square.area(), 8.));
        CHECK(approx_eq(square.perimeter(), 8. * std::sqrt(2.)));
    }

    template<typename S, typename U>
    concept CanCast = requires(S shape) { shape.template cast<U>(); };

    static_assert(CanCast<Segment2f, double> && !CanCast<Segment2f, int>);
    static_assert(CanCast<Aabb3i, float> && !CanCast<Aabb3i, bool>);
    static_assert(CanCast<Rectanglef, int> && !CanCast<Circlef, int>);

    TEST_CASE("Shape casts preserve dimensions and convert every coordinate") {
        constexpr Segment2d segment = span.cast<double>();
        static_assert(segment.start == Vec2d{-2, 1} && segment.end == Vec2d{4, 9});
        constexpr Line3f line = Line3d{{1, 2, 3}, {4, 5, 6}}.cast<float>();
        static_assert(line.origin == Vec3f{1, 2, 3} && line.direction == Vec3f{4, 5, 6});
        constexpr Ray2d ray = Ray2f{{2, -1}, {0, 4}}.cast<double>();
        CHECK(ray.at(2.) == Vec2d{2, 7});
        constexpr Triangle3d tri = Triangle3f{{1, 2, 3}, {3, 4, 5}, {5, 6, 7}}.cast<double>();
        CHECK(tri.a == Vec3d{1, 2, 3});
        CHECK(tri.b == Vec3d{3, 4, 5});
        CHECK(tri.c == Vec3d{5, 6, 7});
        constexpr Planef plane = Planed{{1, 2, 3}, {0, 0, -2}}.cast<float>();
        CHECK(plane.point == Vec3f{1, 2, 3});
        CHECK(plane.normal == Vec3f{0, 0, -2});
    }

    TEST_CASE("Shape casts preserve radii, polygon rotation and side count") {
        constexpr Circled circle = Circlef{{-2, 1}, 2.5f}.cast<double>();
        static_assert(circle.center == Vec2d{-2, 1} && circle.radius == 2.5);
        constexpr Spheref sphere = Sphered{{1, -2, 4}, 3.75}.cast<float>();
        CHECK(sphere.center == Vec3f{1, -2, 4});
        CHECK(sphere.radius == 3.75f);
        constexpr auto polygon = RegularPolygonf{{2, 5}, 1.5f, 7, -0.5f}.cast<double>();
        CHECK(polygon.center == Vec2d{2, 5});
        CHECK(polygon.radius == 1.5);
        CHECK(polygon.sides == 7);
        CHECK(polygon.rotation == -0.5);
    }

    TEST_CASE("Expansion and inset move every face by the supplied padding") {
        constexpr Aabb2f box{{10, 20}, {100, 60}};
        constexpr auto outer = expanded(box, 5.f);
        constexpr auto inner = inset(box, 5.f);
        static_assert(outer.lower == Vec2f{5, 15} && outer.upper == Vec2f{105, 65});
        static_assert(inner.lower == Vec2f{15, 25} && inner.upper == Vec2f{95, 55});
        CHECK(expanded(inner, 5.f).lower == box.lower);
        CHECK(inset(outer, 5.f).upper == box.upper);
        CHECK(inset(box, 20.f).size() == Vec2f{50, 0});
        CHECK(expanded(box, 0.f).size() == box.size());

        constexpr Aabb3i volume{{-4, 2, 0}, {2, 6, 10}};
        constexpr auto flat = inset(volume, 2);
        CHECK(flat.lower == Vec3i{-2, 4, 2});
        CHECK(flat.upper == Vec3i{0, 4, 8});
        CHECK(expanded(volume, 1).size() == Vec3i{8, 6, 12});
        CHECK(volume.cast<double>().center() == Vec3d{-1, 4, 5});
    }

    TEST_CASE("Box and rectangle conversion preserves corners and collapsed axes") {
        constexpr Aabb2i box{{-8, -5}, {-1, 0}};
        constexpr Rectanglei rect = to_rectangle(box);
        static_assert(rect.top_left == box.lower && rect.size == Vec2i{7, 5});
        static_assert(bounds(rect).upper == box.upper);
        constexpr auto point = to_rectangle(Aabb2f{{4.5f, -2.f}, {4.5f, -2.f}});
        CHECK(point.size == Vec2f{});
        CHECK(point.top_left == Vec2f{4.5f, -2.f});
        constexpr auto narrowed = Rectanglef{{-2.75f, 5.5f}, {3.5f, 8.f}}.cast<int>();
        CHECK(narrowed.top_left == Vec2i{-2, 5});
        CHECK(narrowed.size == Vec2i{3, 8});
    }
}
