#include "tm/snapshot.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <system_error>

#include "tm/sim.h"
#include "tm/timer.h"

namespace tmind {

bool SnapshotWriter::open(const std::string& path, const Simulation& s) {
    close();
    const double t0 = now_seconds();

    // Create the output folder (e.g. out/) if it does not exist yet.
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            std::fprintf(stderr, "error: cannot create folder '%s' for --snapshots: %s\n",
                         parent.string().c_str(), ec.message().c_str());
            return false;
        }
    }

    f_ = std::fopen(path.c_str(), "w");
    if (!f_) {
        std::fprintf(stderr, "error: cannot open snapshot file '%s': %s\n", path.c_str(),
                     std::strerror(errno));
        return false;
    }
    buf_.resize(1 << 20);
    std::setvbuf(f_, buf_.data(), _IOFBF, buf_.size());

    path_ = path;
    frames_ = 0;
    last_t_ = -1;
    max_cars_ = s.cfg.snap_max_cars;
    density_.assign(s.net.num_edge_slots(), 0);
    active_.clear();

    std::fprintf(f_,
                 "{\"rows\":%d,\"cols\":%d,\"cells\":%d,\"vehicles\":%d,\"duration\":%d,"
                 "\"signal_mode\":\"%s\",\"snap_every\":%d}\n",
                 s.net.rows, s.net.cols, s.net.L, s.veh.n, s.cfg.duration,
                 signal_name(s.cfg.signal), s.cfg.snap_every);
    seconds_ += now_seconds() - t0;
    return true;
}

void SnapshotWriter::write_frame(const Simulation& s) {
    if (!f_ || s.t == last_t_) return;
    const double t0 = now_seconds();
    last_t_ = s.t;

    // Driving cars and cars per road. Every ACTIVE car has an id in [win_lo, win_hi).
    std::fill(density_.begin(), density_.end(), 0);
    active_.clear();
    for (int i = s.win_lo; i < s.win_hi; ++i) {
        if (s.veh.state[i] != ACTIVE) continue;
        active_.push_back(i);
        ++density_[s.veh.edge[i]];
    }

    std::fprintf(f_, "{\"t\":%d,\"driving\":%lld,\"done\":%lld,\"signal\":[", s.t,
                 s.cnt.inserted - s.cnt.completed, s.cnt.completed);
    const int nj = s.net.num_junctions();
    for (int j = 0; j < nj; ++j) std::fprintf(f_, j ? ",%d" : "%d", int(s.sig.phase[j]));

    std::fputs("],\"density\":[", f_);
    const int ne = s.net.num_edge_slots();
    for (int e = 0; e < ne; ++e) std::fprintf(f_, e ? ",%d" : "%d", s.net.edge_valid[e] ? density_[e] : 0);

    // All driving cars, or an evenly spaced sample of max_cars_ of them.
    std::fputs("],\"cars\":[", f_);
    const long long na = static_cast<long long>(active_.size());
    const long long nw = na > max_cars_ ? max_cars_ : na;
    for (long long k = 0; k < nw; ++k) {
        const int i = active_[static_cast<size_t>(nw == na ? k : k * na / nw)];
        std::fprintf(f_, k ? ",[%d,%d]" : "[%d,%d]", s.veh.edge[i], s.veh.cell[i]);
    }
    std::fputs("]}\n", f_);

    ++frames_;
    seconds_ += now_seconds() - t0;
}

bool SnapshotWriter::close() {
    if (!f_) return true;
    const double t0 = now_seconds();
    const bool failed = std::ferror(f_) != 0;
    const bool close_failed = std::fclose(f_) != 0;
    f_ = nullptr;
    seconds_ += now_seconds() - t0;
    if (failed || close_failed) {
        std::fprintf(stderr, "error: writing snapshot file '%s' failed (disk full?)\n", path_.c_str());
        return false;
    }
    return true;
}

} // namespace tmind
