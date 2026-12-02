#pragma once
#include <math.h>

// Rear camera points along -Z. Gravity points down in device coordinates.
static inline double cameraPitchDegrees(double x, double y, double z) {
    return atan2(z, hypot(x, y)) * (180.0 / M_PI);
}
