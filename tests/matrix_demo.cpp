#include <MiniFB.h>
#include "Matrix.hpp"
#include "MatrixAlgorithms.hpp"
#include <cstdlib>
#include <cmath>
#include <algorithm>

using matrix=Matrix<float>;

// Minimal 5x7 bitmap font (7 rows, 5 bits per row). Only uppercase + space.
static const unsigned char FONT_5X7[][7] = {
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 }, // space
    { 0x04, 0x0A, 0x11, 0x11, 0x1F, 0x11, 0x11 }, // A
    { 0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E }, // B
    { 0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E }, // C
    { 0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E }, // D
    { 0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F }, // E
    { 0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10 }, // F
    { 0x0E, 0x11, 0x10, 0x13, 0x11, 0x11, 0x0F }, // G
    { 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11 }, // H
    { 0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E }, // I
    { 0x01, 0x01, 0x01, 0x01, 0x11, 0x11, 0x0E }, // J
    { 0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11 }, // K
    { 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F }, // L
    { 0x11, 0x1B, 0x15, 0x11, 0x11, 0x11, 0x11 }, // M
    { 0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11 }, // N
    { 0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E }, // O
    { 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10 }, // P
    { 0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D }, // Q
    { 0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11 }, // R
    { 0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E }, // S
    { 0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04 }, // T
    { 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E }, // U
    { 0x11, 0x11, 0x11, 0x0A, 0x0A, 0x04, 0x04 }, // V
    { 0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11 }, // W
    { 0x11, 0x0A, 0x04, 0x04, 0x04, 0x0A, 0x11 }, // X
    { 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04, 0x04 }, // Y
    { 0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F }, // Z
};

static void DrawChar(uint32_t* buffer, uint32_t width, uint32_t height, char c, int ox, int oy, uint32_t color) {
    int idx = (c >= 'A' && c <= 'Z') ? (c - 'A' + 1) : 0;
    const unsigned char* g = FONT_5X7[idx];
    for (int row = 0; row < 7; ++row) {
        for (int col = 0; col < 5; ++col) {
            if (g[row] & (1 << (4 - col))) {
                int x = ox + col;
                int y = oy + row;
                if (x >= 0 && x < (int)width && y >= 0 && y < (int)height)
                    buffer[y * width + x] = color;
            }
        }
    }
}

static void DrawString(uint32_t* buffer, uint32_t width, uint32_t height, const char* str, int ox, int oy, uint32_t color) {
    for (; *str; ++str) {
        char c = *str;
        if (c >= 'a' && c <= 'z') c -= 32;
        DrawChar(buffer, width, height, c, ox, oy, color);
        ox += 6;  // 5 px char + 1 px spacing
    }
}


matrix MakeSquare(float halfSize) {
    // 2 rows (x, y), 4 columns (corners)
    matrix corners(2, 4);
    // bottom-left  (-s, -s)
    corners(0, 0) = -halfSize;  // x
    corners(1, 0) = -halfSize;  // y
    // bottom-right ( s, -s)
    corners(0, 1) =  halfSize;
    corners(1, 1) = -halfSize;
    // top-right    ( s,  s)
    corners(0, 2) =  halfSize;
    corners(1, 2) =  halfSize;
    // top-left     (-s,  s)
    corners(0, 3) = -halfSize;
    corners(1, 3) =  halfSize;
    return corners;
}
matrix MakeRotation2D(float angle) {
    float c = std::cos(angle);
    float s = std::sin(angle);
    matrix R(2, 2);
    R(0, 0) =  c;  R(0, 1) = -s;
    R(1, 0) =  s;  R(1, 1) =  c;
    return R;
}
matrix MakeScale2D(float sx, float sy) {
    matrix S(2, 2);
    S(0, 0) = sx;  S(0, 1) = 0.0f;
    S(1, 0) = 0.0f;  S(1, 1) = sy;
    return S;
}

float cross2D(float ax, float ay, float bx, float by, float px, float py) {
    float abx = bx - ax;
    float aby = by - ay;
    float apx = px - ax;
    float apy = py - ay;

    // 2D cross product: (AB × AP)
    return abx * apy - aby * apx;
}

// Returns true if (px, py) is inside the convex quad with corners (x0,y0)..(x3,y3) in CCW order
bool IsInsideQuad(float px, float py,
    float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3) {
    float c0 = cross2D(x0, y0, x1, y1, px, py);
    float c1 = cross2D(x1, y1, x2, y2, px, py);
    float c2 = cross2D(x2, y2, x3, y3, px, py);
    float c3 = cross2D(x3, y3, x0, y0, px, py);
    return (c0 >= 0 && c1 >= 0 && c2 >= 0 && c3 >= 0) ||
           (c0 <= 0 && c1 <= 0 && c2 <= 0 && c3 <= 0);
}

// Draw a filled rotating square. Updates angle for next frame.
static void DrawRotatingSquare(uint32_t* buffer, uint32_t width, uint32_t height,
    const matrix& localCorners, float cx, float cy, float& angle, uint32_t color) {
    const float angleStep = 0.030f;
    angle += angleStep;

    matrix R = MakeRotation2D(angle);
    matrix localCornersRot = R * localCorners;

    float sx0 = cx + localCornersRot(0, 0), sy0 = cy + localCornersRot(1, 0);
    float sx1 = cx + localCornersRot(0, 1), sy1 = cy + localCornersRot(1, 1);
    float sx2 = cx + localCornersRot(0, 2), sy2 = cy + localCornersRot(1, 2);
    float sx3 = cx + localCornersRot(0, 3), sy3 = cy + localCornersRot(1, 3);

    int minX = static_cast<int>(std::floor(std::min({sx0, sx1, sx2, sx3})));
    int maxX = static_cast<int>(std::ceil(std::max({sx0, sx1, sx2, sx3})));
    int minY = static_cast<int>(std::floor(std::min({sy0, sy1, sy2, sy3})));
    int maxY = static_cast<int>(std::ceil(std::max({sy0, sy1, sy2, sy3})));

    for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
            if (x >= 0 && x < static_cast<int>(width) &&
                y >= 0 && y < static_cast<int>(height) &&
                IsInsideQuad(static_cast<float>(x), static_cast<float>(y),
                    sx0, sy0, sx1, sy1, sx2, sy2, sx3, sy3)) {
                buffer[y * width + x] = color;
            }
        }
    }
}
static void DrawScalingSquare(uint32_t* buffer, uint32_t width, uint32_t height,
    const matrix& localCorners, float cx, float cy, float& scale, float& scaleDir, uint32_t color) {
    const float scaleStep = 0.01f;
    const float scaleMin  = 0.5f;
    const float scaleMax  = 1.5f;

    scale += scaleStep * scaleDir;
    if (scale > scaleMax) {
        scale = scaleMax;
        scaleDir = -1.0f;
    } else if (scale < scaleMin) {
        scale = scaleMin;
        scaleDir = 1.0f;
    }

    matrix S = MakeScale2D(scale, scale);
    matrix localCornersScaled = S * localCorners;

    float sx0 = cx + localCornersScaled(0, 0), sy0 = cy + localCornersScaled(1, 0);
    float sx1 = cx + localCornersScaled(0, 1), sy1 = cy + localCornersScaled(1, 1);
    float sx2 = cx + localCornersScaled(0, 2), sy2 = cy + localCornersScaled(1, 2);
    float sx3 = cx + localCornersScaled(0, 3), sy3 = cy + localCornersScaled(1, 3);

    int minX = static_cast<int>(std::floor(std::min({ sx0, sx1, sx2, sx3 })));
    int maxX = static_cast<int>(std::ceil (std::max({ sx0, sx1, sx2, sx3 })));
    int minY = static_cast<int>(std::floor(std::min({ sy0, sy1, sy2, sy3 })));
    int maxY = static_cast<int>(std::ceil (std::max({ sy0, sy1, sy2, sy3 })));

    for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
            if (x >= 0 && x < static_cast<int>(width) &&
                y >= 0 && y < static_cast<int>(height) &&
                IsInsideQuad(static_cast<float>(x), static_cast<float>(y),
                    sx0, sy0, sx1, sy1, sx2, sy2, sx3, sy3)) {
                buffer[y * width + x] = color;
            }
        }
    }
}

// Bottom-left: translating square (moves left-right like a ping-pong)
static void DrawTranslatingSquare(uint32_t* buffer, uint32_t width, uint32_t height,
    const matrix& localCorners, float baseCx, float baseCy, float& phase, uint32_t color) {
    const float phaseStep = 0.05f;
    const float amplitude = 60.0f;
    phase += phaseStep;

    float cx = baseCx + amplitude * std::sin(phase);
    float cy = baseCy;

    float sx0 = cx + localCorners(0, 0), sy0 = cy + localCorners(1, 0);
    float sx1 = cx + localCorners(0, 1), sy1 = cy + localCorners(1, 1);
    float sx2 = cx + localCorners(0, 2), sy2 = cy + localCorners(1, 2);
    float sx3 = cx + localCorners(0, 3), sy3 = cy + localCorners(1, 3);

    int minX = static_cast<int>(std::floor(std::min({ sx0, sx1, sx2, sx3 })));
    int maxX = static_cast<int>(std::ceil (std::max({ sx0, sx1, sx2, sx3 })));
    int minY = static_cast<int>(std::floor(std::min({ sy0, sy1, sy2, sy3 })));
    int maxY = static_cast<int>(std::ceil (std::max({ sy0, sy1, sy2, sy3 })));

    for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
            if (x >= 0 && x < static_cast<int>(width) &&
                y >= 0 && y < static_cast<int>(height) &&
                IsInsideQuad(static_cast<float>(x), static_cast<float>(y),
                    sx0, sy0, sx1, sy1, sx2, sy2, sx3, sy3)) {
                buffer[y * width + x] = color;
            }
        }
    }
}

// Bottom-right: shearing square (leans back and forth)
static void DrawShearingSquare(uint32_t* buffer, uint32_t width, uint32_t height,
    const matrix& localCorners, float cx, float cy, float& shearPhase, uint32_t color) {
    const float phaseStep = 0.04f;
    const float shearAmp  = 0.6f;
    shearPhase += phaseStep;

    float k = shearAmp * std::sin(shearPhase); // shear factor
    matrix Sh(2, 2);
    Sh(0, 0) = 1.0f; Sh(0, 1) = k;
    Sh(1, 0) = 0.0f; Sh(1, 1) = 1.0f;

    matrix localCornersSheared = Sh * localCorners;

    float sx0 = cx + localCornersSheared(0, 0), sy0 = cy + localCornersSheared(1, 0);
    float sx1 = cx + localCornersSheared(0, 1), sy1 = cy + localCornersSheared(1, 1);
    float sx2 = cx + localCornersSheared(0, 2), sy2 = cy + localCornersSheared(1, 2);
    float sx3 = cx + localCornersSheared(0, 3), sy3 = cy + localCornersSheared(1, 3);

    int minX = static_cast<int>(std::floor(std::min({ sx0, sx1, sx2, sx3 })));
    int maxX = static_cast<int>(std::ceil (std::max({ sx0, sx1, sx2, sx3 })));
    int minY = static_cast<int>(std::floor(std::min({ sy0, sy1, sy2, sy3 })));
    int maxY = static_cast<int>(std::ceil (std::max({ sy0, sy1, sy2, sy3 })));

    for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
            if (x >= 0 && x < static_cast<int>(width) &&
                y >= 0 && y < static_cast<int>(height) &&
                IsInsideQuad(static_cast<float>(x), static_cast<float>(y),
                    sx0, sy0, sx1, sy1, sx2, sy2, sx3, sy3)) {
                buffer[y * width + x] = color;
            }
        }
    }
}


int main() {
    uint32_t width = 800, height = 600;
    uint32_t* buffer = (uint32_t*)malloc(width * height * 4);
    struct mfb_window* window = mfb_open_ex("ilayda kareleri", width, height, WF_RESIZABLE);
    if (!window) return -1;

    // Clear to black
    for (uint32_t i = 0; i < width * height; ++i)
        buffer[i] = MFB_ARGB(0xff, 0, 0, 0);

    uint32_t black  = MFB_ARGB(0xff, 0,   0,   0);
    uint32_t purple = MFB_ARGB(0xff, 255, 0, 255);
    uint32_t lineColor = MFB_ARGB(0xff, 80, 80, 80);  // gray divider lines
    uint32_t textColor = MFB_ARGB(0xff, 220, 220, 220);  // light gray text

    float halfSize = 100.0f;

    // Top-left: rotating square
    float cxLeft   = width  / 4.0f;
    float cyLeft   = height / 4.0f;
    float angleLeft = 0.0f;

    // Top-right: scaling square
    float cxRight      = 3.0f * width  / 4.0f;
    float cyRight      =        height / 4.0f;
    float scaleRight   = 1.0f;
    float scaleDirRight = 1.0f;

    // Bottom-left: translating square
    float baseCxBL = width  / 4.0f;
    float baseCyBL = 3.0f * height / 4.0f;
    float phaseBL  = 0.0f;

    // Bottom-right: shearing square
    float cxBR      = 3.0f * width  / 4.0f;
    float cyBR      = 3.0f * height / 4.0f;
    float shearPhaseBR = 0.0f;
    
    matrix localCorners = MakeSquare(halfSize);
    mfb_update_state state;
    do {
        for (uint32_t i = 0; i < width * height; ++i)
            buffer[i] = black;

        // Top-left: rotating
        DrawRotatingSquare(buffer, width, height, localCorners, cxLeft, cyLeft, angleLeft, purple);

        // Top-right: scaling (ping-pong)
        DrawScalingSquare(buffer, width, height, localCorners, cxRight, cyRight, scaleRight, scaleDirRight, purple);

        // Bottom-left: translating
        DrawTranslatingSquare(buffer, width, height, localCorners, baseCxBL, baseCyBL, phaseBL, purple);

        // Bottom-right: shearing
        DrawShearingSquare(buffer, width, height, localCorners, cxBR, cyBR, shearPhaseBR, purple);
        // Divide screen into 4 equal areas: vertical and horizontal lines through screen center
        int centerX = static_cast<int>(width / 2);
        int centerY = static_cast<int>(height / 2);
        for (uint32_t y = 0; y < height; ++y)
            if (centerX >= 0 && centerX < static_cast<int>(width))
                buffer[y * width + centerX] = lineColor;
        for (uint32_t x = 0; x < width; ++x)
            if (centerY >= 0 && centerY < static_cast<int>(height))
                buffer[centerY * width + x] = lineColor;

        // Labels for each quadrant
        DrawString(buffer, width, height, "TOP LEFT",  20, 20, textColor);
        DrawString(buffer, width, height, "TOP RIGHT", width / 2 + 20, 20, textColor);
        DrawString(buffer, width, height, "BOTTOM LEFT",  20, height / 2 + 20, textColor);
        DrawString(buffer, width, height, "BOTTOM RIGHT", width / 2 + 20, height / 2 + 20, textColor);
        
        state = mfb_update_ex(window, buffer, width, height);
        if (state != STATE_OK) break;
    } while (mfb_wait_sync(window));
    free(buffer);
    return 0;
}