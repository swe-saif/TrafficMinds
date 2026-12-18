#include <cstdio>
#include <fstream>

#include "tm/sim.h"

namespace tmind {

Summary summarize(const Simulation& s) {
    Summary r;
    const Vehicles& v = s.veh;
    uint64_t h = 1469598103934665603ull;                 // FNV-1a over the final state
    auto mix = [&h](long long x) {
        for (int k = 0; k < 8; ++k) {
            h ^= static_cast<uint64_t>((x >> (8 * k)) & 0xFF);
            h *= 1099511628211ull;
        }
    };
    for (int i = 0; i < v.n; ++i) {
        if (v.state[i] == ACTIVE) ++r.active;
        else if (v.state[i] == PENDING) ++r.pending;
        mix(v.state[i]);
        mix(v.edge[i]);
        mix(v.cell[i]);
        mix(v.speed[i]);
        mix(v.finish[i]);
        mix(v.wait[i]);
    }
    r.completed = s.cnt.completed;
    if (r.completed > 0) {
        r.mean_travel = static_cast<double>(s.cnt.sum_travel) / r.completed;
        r.mean_wait = static_cast<double>(s.cnt.sum_wait) / r.completed;
    }
    r.checksum = h;
    return r;
}

void print_summary(const Simulation& s, const Summary& sum, const std::string& version,
                   int threads, double sim_seconds) {
    const Config& c = s.cfg;
    const double rtf = sim_seconds > 0 ? s.t / sim_seconds : 0;
    std::printf("\n=== TrafficMinds (%s, %d thread%s, schedule %s%s) ===\n", version.c_str(), threads,
                threads == 1 ? "" : "s", c.schedule.c_str(),
                c.chunk > 0 ? (", chunk " + std::to_string(c.chunk)).c_str() : "");
    std::printf("city        %d x %d junctions, %d cells/road, signals: %s\n", c.rows, c.cols,
                c.edge_cells, signal_name(c.signal));
    std::printf("vehicles    %d trips, simulated %d s\n", s.veh.n, s.t);
    std::printf("result      completed %lld | still driving %lld | not yet departed %lld\n",
                sum.completed, sum.active, sum.pending);
    std::printf("            mean travel %.1f s | mean stopped %.1f s | signal switches %lld\n",
                sum.mean_travel, sum.mean_wait, s.cnt.switches);
    std::printf("time        setup %.3f s | simulation %.3f s | real-time factor %.1fx\n",
                s.setup_seconds, sim_seconds, rtf);
    std::printf("phases      vehicles %.3f | occupancy %.3f | queues %.3f | junctions %.3f s\n",
                s.times.vehicles, s.times.occupancy, s.times.queues, s.times.junctions);
    std::printf("checksum    %016llx\n", static_cast<unsigned long long>(sum.checksum));
}

void append_csv(const Simulation& s, const Summary& sum, const std::string& version, int threads,
                double sim_seconds) {
    const Config& c = s.cfg;
    bool need_header = true;
    {
        std::ifstream probe(c.csv_out);
        need_header = !probe.good() || probe.peek() == std::ifstream::traits_type::eof();
    }
    FILE* f = std::fopen(c.csv_out.c_str(), "a");
    if (!f) {
        std::fprintf(stderr, "warning: cannot write %s\n", c.csv_out.c_str());
        return;
    }
    if (need_header)
        std::fprintf(f,
                     "label,version,threads,schedule,chunk,rows,cols,vehicles,duration,signal,"
                     "setup_s,sim_s,t_vehicles,t_occupancy,t_queues,t_junctions,rtf,"
                     "completed,active,pending,mean_travel,mean_wait,checksum\n");
    std::fprintf(f, "%s,%s,%d,%s,%d,%d,%d,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%lld,%lld,%lld,%.3f,%.3f,%016llx\n",
                 c.label.c_str(), version.c_str(), threads, c.schedule.c_str(), c.chunk, c.rows, c.cols,
                 s.veh.n, s.t, signal_name(c.signal), s.setup_seconds, sim_seconds, s.times.vehicles,
                 s.times.occupancy, s.times.queues, s.times.junctions,
                 sim_seconds > 0 ? s.t / sim_seconds : 0.0, sum.completed, sum.active, sum.pending,
                 sum.mean_travel, sum.mean_wait, static_cast<unsigned long long>(sum.checksum));
    std::fclose(f);
}

} // namespace tmind
