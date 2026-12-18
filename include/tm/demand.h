// TrafficMinds - travel demand (trips) and route building.
#pragma once
#include <string>
#include <vector>
#include "tm/config.h"
#include "tm/model.h"

namespace tmind {

// Random trips with a configurable downtown hotspot (creates uneven load on purpose).
std::vector<Trip> synthetic_trips(const Config& cfg, const Network& net);

// CSV with header: depart,origin_row,origin_col,dest_row,dest_col
// (produced from NYC TLC or SUMO data by the converter scripts). Throws on error.
std::vector<Trip> load_trips_csv(const std::string& path, const Network& net);

// Fills `veh` from the trips and builds a shortest (Manhattan) route for each.
void build_vehicles(const std::vector<Trip>& trips, const Network& net, uint64_t seed,
                    Vehicles& veh);

} // namespace tmind
