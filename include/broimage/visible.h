#pragma once

// How much of the difference between two pictures is to be seen: a measure of
// broimage's own, which no viewers' judgments have been fitted to. It is good
// for ordering versions of one picture and for stopping at a wanted closeness,
// not for comparing with the numbers of other measures.
//
// Both are taken to OKLab. At four sizes, each half the one before, the
// difference in every channel is told apart into what a small blur leaves (a
// shift of tone) and the rest (detail lost or made up), each against how much
// of it shows in a flat place: 0.02 in lightness, a little more in colour. The
// detail of the reference itself hides differences in detail, but not its own
// going: how strong the detail around a place is, is compared as well, so that
// grain smoothed away counts, and grain put in. The places are
// put together by the fourth power, so that a bad corner is not averaged away.
// 0: the same; about 1: what can just be seen in flat places; rising from there.

#include <cstdint>
#include <memory>

namespace broimage {

class VisibleDifference {
public:
    /// The reference: 1 to 4 channels, a second or fourth one straight alpha;
    /// rows lie close. With alpha the difference is the greater of those over
    /// black and over white.
    VisibleDifference(const uint8_t* pixels, int width, int height, int channels);
    ~VisibleDifference();
    VisibleDifference(VisibleDifference&&) noexcept;
    VisibleDifference& operator=(VisibleDifference&&) noexcept;

    /// Of a picture of the same size, of `channels` of its own.
    double of(const uint8_t* pixels, int channels) const;

private:
    struct Parts;
    std::unique_ptr<Parts> parts_;
};

} // namespace broimage
