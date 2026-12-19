// TrafficMinds - snapshot output for the replay viewer (tools/viewer.html).
//
// JSON Lines: one header line, then one line per frame.
//   {"rows":R,"cols":C,"cells":L,"vehicles":N,"duration":D,"signal_mode":"fixed|maxpressure","snap_every":K}
//   {"t":120,"driving":1234,"done":56,"signal":[...],"density":[...],"cars":[[edge,cell],...]}
// signal  = phase per junction (0 = north-south green, 1 = east-west green)
// density = cars on each road slot (0 for invalid border slots)
// cars    = [edge slot, cell] of every driving car, or an evenly spaced sample of at most
//           cfg.snap_max_cars of them
// The writer only reads the simulation, so it never changes the result or the checksum.
// It times itself, so the driver can leave snapshot time out of the simulation timing.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

namespace tmind {

struct Simulation;

class SnapshotWriter {
public:
    SnapshotWriter() = default;
    ~SnapshotWriter() { close(); }
    SnapshotWriter(const SnapshotWriter&) = delete;
    SnapshotWriter& operator=(const SnapshotWriter&) = delete;

    // Creates the parent folder if it is missing, opens path and writes the header line.
    // Returns false (after printing an error) if the file cannot be written.
    bool open(const std::string& path, const Simulation& s);
    // Writes the current state as one frame. Does nothing if not open or if this step
    // was already written.
    void write_frame(const Simulation& s);
    // Flushes and closes. Returns false (after printing an error) if a write failed.
    bool close();

    bool is_open() const { return f_ != nullptr; }
    int frames() const { return frames_; }
    double seconds() const { return seconds_; }   // total time spent in open/write/close
    const std::string& path() const { return path_; }

private:
    std::FILE* f_ = nullptr;
    std::string path_;
    std::vector<char> buf_;      // stdio buffer
    std::vector<int> density_;   // per edge slot
    std::vector<int> active_;    // ids of driving cars
    int frames_ = 0;
    int last_t_ = -1;
    int max_cars_ = 0;
    double seconds_ = 0;
};

} // namespace tmind
