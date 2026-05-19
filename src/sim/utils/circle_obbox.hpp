#pragma once

#include <cmath>

namespace madsimple::utils {

// True when a circle overlaps an oriented rectangle in the XY plane.
// Box center and half-extents are in the box's local frame (forward = +x, left = +y).
inline bool circleIntersectsOrientedBox(float box_cx,
                                        float box_cy,
                                        float fwd_x,
                                        float fwd_y,
                                        float left_x,
                                        float left_y,
                                        float half_length,
                                        float half_width,
                                        float circle_x,
                                        float circle_y,
                                        float circle_radius)
{
    const float rel_x = circle_x - box_cx;
    const float rel_y = circle_y - box_cy;
    const float local_x = rel_x * fwd_x + rel_y * fwd_y;
    const float local_y = rel_x * left_x + rel_y * left_y;

    const float clamp_x =
        fminf(fmaxf(local_x, -half_length), half_length);
    const float clamp_y =
        fminf(fmaxf(local_y, -half_width), half_width);

    const float dx = local_x - clamp_x;
    const float dy = local_y - clamp_y;
    const float radius_sq = circle_radius * circle_radius;
    return dx * dx + dy * dy < radius_sq;
}

}
