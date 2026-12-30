#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

static inline double qat_parabolic_radius(double minimum, double ratio, int cycles, double progress) {
    const double phase = std::acos(-1.0) * cycles * std::clamp(progress, 0.0, 1.0);
    const double sine = std::sin(phase);
    return minimum * (1.0 + (ratio - 1.0) * sine * sine);
}

static inline double qat_parabolic_vertex(double h, double loss0, double loss1, double loss2) {
    const double left = loss1 - loss0;
    const double curvature = (loss2 - loss1) - left;
    const double noise = 8 * std::numeric_limits<double>::epsilon() *
        std::max({std::fabs(loss0), std::fabs(loss1), std::fabs(loss2)});
    if (!std::isfinite(curvature) || curvature <= std::max(1e-14, noise)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double vertex = h * (0.5 - left / curvature);
    return vertex > 0.0 && vertex < 2.0 * h ? vertex : std::numeric_limits<double>::quiet_NaN();
}
