#include "tm/demand.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

#include "tm/rng.h"

namespace tmind {

std::vector<Trip> synthetic_trips(const Config& cfg, const Network& net) {
    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::normal_distribution<double> G(0.0, 1.0);
    const int J = net.num_junctions();

    auto pick = [&]() -> int {
        if (U(rng) < cfg.hotspot) {
            double r = (net.rows - 1) / 2.0 + G(rng) * cfg.hotspot_sigma * net.rows;
            double c = (net.cols - 1) / 2.0 + G(rng) * cfg.hotspot_sigma * net.cols;
            int ri = std::clamp(static_cast<int>(std::lround(r)), 0, net.rows - 1);
            int ci = std::clamp(static_cast<int>(std::lround(c)), 0, net.cols - 1);
            return ri * net.cols + ci;
        }
        return std::min(static_cast<int>(U(rng) * J), J - 1);
    };

    std::vector<Trip> trips(cfg.vehicles);
    for (auto& tr : trips) {
        tr.origin = pick();
        do { tr.dest = pick(); } while (tr.dest == tr.origin);
        tr.depart = std::min(static_cast<int>(U(rng) * cfg.demand_window), cfg.demand_window - 1);
    }
    return trips;
}

std::vector<Trip> load_trips_csv(const std::string& path, const Network& net) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open trips file: " + path);
    std::vector<Trip> trips;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (line.empty() || line[0] == '#') continue;
        if (lineno == 1 && line.find("depart") != std::string::npos) continue;  // header
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        int dep, r0, c0, r1, c1;
        if (!(ss >> dep >> r0 >> c0 >> r1 >> c1))
            throw std::runtime_error("bad trip line " + std::to_string(lineno) + " in " + path);
        auto inside = [&](int r, int c) { return r >= 0 && r < net.rows && c >= 0 && c < net.cols; };
        if (!inside(r0, c0) || !inside(r1, c1) || dep < 0)
            throw std::runtime_error("trip outside the grid on line " + std::to_string(lineno));
        Trip tr{dep, r0 * net.cols + c0, r1 * net.cols + c1};
        if (tr.origin != tr.dest) trips.push_back(tr);
    }
    return trips;
}

void build_vehicles(const std::vector<Trip>& trips, const Network& net, uint64_t seed,
                    Vehicles& veh) {
    veh.resize(static_cast<int>(trips.size()));
    for (int i = 0; i < veh.n; ++i) {
        const Trip& tr = trips[i];
        veh.origin[i] = tr.origin;
        veh.depart[i] = tr.depart;
        veh.route_off[i] = static_cast<int>(veh.route_edges.size());

        int cur = tr.origin;
        int r = cur / net.cols, c = cur % net.cols;
        const int r1 = tr.dest / net.cols, c1 = tr.dest % net.cols;
        auto go = [&](int d) {
            veh.route_edges.push_back(cur * 4 + d);
            cur = net.neighbor(cur, d);
            r = cur / net.cols;
            c = cur % net.cols;
        };
        auto horizontal = [&] { while (c != c1) go(c < c1 ? E : W); };
        auto vertical = [&] { while (r != r1) go(r < r1 ? S : N); };
        // Half the drivers go east/west first, half north/south first.
        if (splitmix64(seed ^ (0xABCDull + static_cast<uint64_t>(i))) & 1) { horizontal(); vertical(); }
        else { vertical(); horizontal(); }

        veh.route_len[i] = static_cast<int>(veh.route_edges.size()) - veh.route_off[i];
    }
}

} // namespace tmind
