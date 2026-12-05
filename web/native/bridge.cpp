#include <emscripten.h>
#include "inspireface.h"

// One instance per dedicated face worker. SDK token/feature pointers remain
// valid only until the next native call that replaces their backing storage.
namespace {
constexpr int maxFaces = 16;
HFSession session{};
HFImageStream stream{};
HFMultipleFaceData faces{};
int rows[maxFaces][7];
}
extern "C" {
EMSCRIPTEN_KEEPALIVE int initialize() {
    int rc = HFLaunchInspireFace("/Pikachu");
    if (rc) return rc;
    rc = HFCreateInspireFaceSessionOptional(HF_ENABLE_FACE_RECOGNITION | HF_ENABLE_QUALITY,
        HF_DETECT_MODE_LIGHT_TRACK, maxFaces, 320, -1, &session);
    if (rc) return rc;
    HFSessionSetTrackModeSmoothRatio(session, 0.06f);
    HFSessionSetTrackModeNumSmoothCacheFrame(session, 15);
    HFSessionSetTrackModeDetectInterval(session, 5);
    rc = HFCreateImageStreamEmpty(&stream);
    if (rc) return rc;
    return HFImageStreamSetFormat(stream, HF_STREAM_RGBA);
}

EMSCRIPTEN_KEEPALIVE unsigned char* allocatePixels(int bytes) {
    return new unsigned char[bytes];
}
EMSCRIPTEN_KEEPALIVE void freePixels(unsigned char* pixels) { delete[] pixels; }

EMSCRIPTEN_KEEPALIVE int detect(unsigned char* pixels, int width, int height) {
    if (HFImageStreamSetBuffer(stream, pixels, width, height) ||
        HFExecuteFaceTrack(session, stream, &faces)) return -1;
    for (int i = 0; i < faces.detectedNum; ++i) {
        const auto& r = faces.rects[i];
        rows[i][0] = faces.trackIds[i];
        rows[i][1] = r.x; rows[i][2] = r.y;
        rows[i][3] = r.x + r.width; rows[i][4] = r.y + r.height;
        HPoint2f points[5];
        if (HFGetFaceFiveKeyPointsFromFaceToken(faces.tokens[i], points, 5) == 0) {
            rows[i][5] = (points[3].x + points[4].x) * 0.5f;
            rows[i][6] = (points[3].y + points[4].y) * 0.5f;
        } else {
            rows[i][5] = r.x + r.width / 2;
            rows[i][6] = r.y + r.height * 3 / 4;
        }
    }
    return faces.detectedNum;
}
EMSCRIPTEN_KEEPALIVE const int* detections() { return &rows[0][0]; }
EMSCRIPTEN_KEEPALIVE float quality(int i) {
    float score = 0;
    HFFaceQualityDetect(session, faces.tokens[i], &score);
    return score;
}
EMSCRIPTEN_KEEPALIVE int featureLength() {
    int length = 0;
    HFGetFeatureLength(&length);
    return length;
}
EMSCRIPTEN_KEEPALIVE const float* embedding(int i) {
    HFFaceFeature feature{};
    if (i < 0 || i >= faces.detectedNum ||
        HFFaceFeatureExtract(session, stream, faces.tokens[i], &feature)) return nullptr;
    return feature.data;
}
}
