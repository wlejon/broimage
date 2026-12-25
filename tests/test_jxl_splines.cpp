// JPEG XL's splines: read from bits written here, and drawn where they should be.

#include "jxl_frame.h"
#include "jxl_write.h"

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

static int g_failed = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed;                                                \
        }                                                              \
    } while (0)

using namespace broimage::detail;

namespace {

/// Numbers in the splines' six contexts, as a file has them.
std::vector<uint8_t> coded(const std::vector<std::pair<std::size_t, uint32_t>>& said) {
    std::vector<jxl_out::Counts> counts(6, jxl_out::Counts{});
    for (const auto& [context, v] : said) ++counts[context][jxl_out::token_of(v).symbol];
    jxl_out::Writer w;
    const jxl_out::Codes codes = jxl_out::write_codes(w, counts);
    for (const auto& [context, v] : said) codes.put(w, context, v);
    return w.aligned();
}

jxl::Splines straight() {
    jxl::Splines s;
    s.all.resize(1);
    s.all[0].points = {{10, 20}, {50, 20}, {90, 20}};
    s.all[0].series[1][0] = 10;  // 0.75 of luma throughout
    s.all[0].series[3][0] = 9;   // three pixels wide
    return s;
}

} // namespace

int main() {
    // Two: one of three points, one of a single point begun from the first's start.
    std::vector<std::pair<std::size_t, uint32_t>> said{{2, 1}, {1, 10}, {1, 20}, {1, jxl_out::packed_sign(-4)}, {1, jxl_out::packed_sign(5)}, {0, jxl_out::packed_sign(-3)}};
    said.insert(said.end(), {{3, 2}, {4, jxl_out::packed_sign(40)}, {4, 0}, {4, 0}, {4, 0}});
    for (std::size_t i = 0; i < 128; ++i) said.push_back({5, jxl_out::packed_sign(i == 32 ? 10 : i == 96 ? 9 : i == 5 ? -7 : 0)});
    said.push_back({3, 0});
    for (std::size_t i = 0; i < 128; ++i) said.push_back({5, 0});
    const std::vector<uint8_t> file = coded(said);
    try {
        jxl::Bits b(file.data(), file.size());
        const jxl::Splines s = jxl::read_splines(b, 100, 40);
        CHECK(s.adjust == -3 && s.all.size() == 2);
        CHECK(s.all[0].points == straight().all[0].points);
        CHECK(s.all[0].series[1][0] == 10 && s.all[0].series[3][0] == 9 && s.all[0].series[0][5] == -7);
        CHECK(s.all[1].points.size() == 1 && s.all[1].points[0][0] == 6 && s.all[1].points[0][1] == 25);
    } catch (const jxl::Error& e) {
        std::fprintf(stderr, "FAIL %s\n", e.why);
        ++g_failed;
    }

    // Across a line of that width a Gaussian, whose height is the colour over the root of two pi.
    jxl::Planes px(3, jxl::Plane(100, 40));
    jxl::draw_splines(px, straight(), 0, 1);
    const float top = px[1].row(20)[50], want = 0.75f * 0.39894f;
    std::printf("on the line %.4f, expected about %.4f\n", double(top), double(want));
    CHECK(std::fabs(top - want) < 0.03f * want);
    CHECK(std::fabs(px[1].row(17)[50] - top * std::exp(-0.5f)) < 0.03f * want);
    CHECK(std::fabs(px[1].row(17)[50] - px[1].row(23)[50]) < 1e-4f);
    CHECK(std::fabs(px[2].row(20)[50] - top) < 1e-6f && px[0].row(20)[50] == 0);
    CHECK(px[1].row(0)[50] == 0 && px[1].row(20)[99] < top / 10);

    // Of no width: nothing.
    jxl::Splines thin = straight();
    thin.all[0].series[3][0] = 0;
    jxl::Planes none(3, jxl::Plane(100, 40));
    jxl::draw_splines(none, thin, 0, 1);
    CHECK(none[1].row(20)[50] == 0);

    // One that would take for ever is refused, and a cut file is not read past its end.
    jxl::Splines huge = straight();
    huge.all[0].series[3][0] = 1 << 24;
    huge.all[0].points.clear();
    for (int i = 0; i < 4000; ++i) huge.all[0].points.push_back({float(i % 2) * 8000000, float(i)});
    bool refused = false;
    try {
        jxl::draw_splines(px, huge, 0, 1);
    } catch (const jxl::Error&) {
        refused = true;
    }
    CHECK(refused);
    for (std::size_t n = 0; n < file.size(); ++n) {
        try {
            jxl::Bits b(file.data(), n);
            jxl::read_splines(b, 100, 40);
        } catch (const jxl::Error&) {
            continue;
        }
        CHECK(n + 1 == file.size());  // the last byte may be only padding
    }

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
