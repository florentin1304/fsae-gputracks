#pragma once

#include "map/map.hpp"
#include "utils/centerline_arc.hpp"

#include <madrona/crash.hpp>
#include <madrona/json.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include <simdjson.h>

namespace madsimple {

inline uint32_t countAvailableTracks(const std::string &tracks_dir)
{
    uint32_t count = 0;
    for (const auto &entry :
         std::filesystem::directory_iterator(tracks_dir)) {
        if (entry.is_directory() &&
            entry.path().filename().string().rfind("track_", 0) == 0) {
            ++count;
        }
    }
    return count;
}

inline MapData loadTrack(const std::string &tracks_dir, uint32_t track_index)
{
    char folder[32];
    std::snprintf(folder, sizeof(folder), "track_%06u", track_index);
    std::string path = tracks_dir + "/" + folder + "/track.json";

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    simdjson::error_code jerr = parser.load(path).get(doc);
    REQ_JSON(jerr);

    MapData map{};

    auto fillCones = [](simdjson::dom::array arr,
                        Cone *dst, int32_t &count, int32_t max_count) {
        for (simdjson::dom::element pt : arr) {
            if (count >= max_count) break;
            simdjson::dom::array xy;
            simdjson::error_code e = pt.get_array().get(xy);
            REQ_JSON(e);
            simdjson::dom::element ex, ey;
            e = xy.at(0).get(ex);
            REQ_JSON(e);
            e = xy.at(1).get(ey);
            REQ_JSON(e);
            double xd, yd;
            e = ex.get_double().get(xd);
            REQ_JSON(e);
            e = ey.get_double().get(yd);
            REQ_JSON(e);
            dst[count].x = (float)xd;
            dst[count].y = (float)yd;
            ++count;
        }
    };

    simdjson::dom::array cones_left;
    simdjson::error_code e = doc["cones_left"].get_array().get(cones_left);
    REQ_JSON(e);
    fillCones(cones_left, map.leftCones, map.numLeftCones, kMaxLeftCones);

    simdjson::dom::array cones_right;
    e = doc["cones_right"].get_array().get(cones_right);
    REQ_JSON(e);
    fillCones(cones_right, map.rightCones, map.numRightCones, kMaxRightCones);

    simdjson::dom::array centerline;
    e = doc["centerline"].get_array().get(centerline);
    REQ_JSON(e);

    for (simdjson::dom::element pt : centerline) {
        if (map.numCenterlinePoints >= kMaxCenterlinePoints) break;
        simdjson::dom::array xy;
        e = pt.get_array().get(xy);
        REQ_JSON(e);
        simdjson::dom::element ex, ey;
        e = xy.at(0).get(ex);
        REQ_JSON(e);
        e = xy.at(1).get(ey);
        REQ_JSON(e);
        double xd, yd;
        e = ex.get_double().get(xd);
        REQ_JSON(e);
        e = ey.get_double().get(yd);
        REQ_JSON(e);
        map.centerline[map.numCenterlinePoints++] = {
            (float)xd, (float)yd,
        };
    }

    if (map.numCenterlinePoints >= 1) {
        map.startX = map.centerline[0].x;
        map.startY = map.centerline[0].y;
    }
    if (map.numCenterlinePoints >= 2) {
        float dx = map.centerline[1].x - map.centerline[0].x;
        float dy = map.centerline[1].y - map.centerline[0].y;
        map.startHeading = std::atan2(dy, dx);

        Centerline cl{};
        cl.count = map.numCenterlinePoints;
        for (int32_t i = 0; i < cl.count; ++i) {
            cl.points[i] = map.centerline[i];
        }

        const int32_t mid_i = utils::midpointCenterlineIndex(cl);
        map.midCheckpointX = cl.points[mid_i].x;
        map.midCheckpointY = cl.points[mid_i].y;

        const float lap_len = utils::closedLoopLength(cl);
        map.checkpointRadius = 0.04f * lap_len;
        if (map.checkpointRadius < 3.f) map.checkpointRadius = 3.f;
        if (map.checkpointRadius > 8.f) map.checkpointRadius = 8.f;
    } else {
        map.midCheckpointX = map.startX;
        map.midCheckpointY = map.startY;
        map.checkpointRadius = 5.f;
    }

    return map;
}

}  // namespace madsimple
